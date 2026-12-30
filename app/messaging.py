import logging
import smtplib
import threading
import time
from collections.abc import Callable
from concurrent.futures import Executor
from pathlib import Path
from typing import Protocol
from urllib.parse import quote

import httpx
import paho.mqtt.client as mqtt
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from app.config import Settings
from app.contracts import ConfirmedIncidentEvent
from app.events import EventBroker
from app.notifications import EmailNotifier, NotificationDeliveryError, TelegramNotifier
from app.repository import IncidentRepository

logger = logging.getLogger(__name__)


class IncidentNotifier:
    def __init__(self, settings: Settings, repository: IncidentRepository) -> None:
        self._settings = settings
        self._repository = repository
        self._email = EmailNotifier(settings)
        self._telegram = TelegramNotifier(settings)

    def notify(
        self,
        event: ConfirmedIncidentEvent,
        evidence_path: Path | None = None,
        channels: set[str] | None = None,
    ) -> None:
        evidence_url = (
            f"{self._settings.public_api_base_url.rstrip('/')}"
            f"/api/v1/incidents/{event.event_id}/evidence"
        )
        destinations: list[tuple[str, Callable[[], str | None]]] = []
        configured_channels = self._settings.notification_channels
        if "telegram" in configured_channels and (channels is None or "telegram" in channels):
            destinations.append(
                (
                    "telegram",
                    lambda: self._telegram.send_incident(event, evidence_url, evidence_path),
                )
            )
        if "n8n" in configured_channels and (channels is None or "n8n" in channels):
            destinations.append(
                (
                    "n8n",
                    lambda: self._send_n8n(event, evidence_url),
                )
            )
        if "email" in configured_channels and (channels is None or "email" in channels):
            destinations.append(
                (
                    "email",
                    lambda: self._send_email(event, evidence_path, evidence_url),
                )
            )

        if not destinations:
            self._repository.record_notification(str(event.event_id), "none", "not_configured")
            logger.warning("No notification destination configured for %s", event.event_id)
            return

        for channel, send in destinations:
            for attempt in range(3):
                try:
                    delivery_status = send() or "sent"
                    self._repository.record_notification(
                        str(event.event_id), channel, delivery_status
                    )
                    break
                except (
                    httpx.HTTPError,
                    OSError,
                    RuntimeError,
                    smtplib.SMTPException,
                ) as exc:
                    if attempt < 2 and self._is_retryable(exc):
                        logger.warning(
                            "Retrying notification for incident %s on %s (attempt %s of 3)",
                            event.event_id,
                            channel,
                            attempt + 2,
                        )
                        time.sleep(0.5 * (2**attempt))
                        continue
                    error = str(exc)
                    self._repository.record_notification(
                        str(event.event_id), channel, "failed", error
                    )
                    self._repository.set_notification_error(str(event.event_id), error)
                    logger.error(
                        "Notification delivery failed for incident %s on %s: %s",
                        event.event_id,
                        channel,
                        error,
                    )
                    break

    @staticmethod
    def _is_retryable(error: Exception) -> bool:
        if isinstance(error, NotificationDeliveryError):
            return error.retryable
        return isinstance(
            error,
            (
                httpx.TransportError,
                OSError,
                smtplib.SMTPConnectError,
                smtplib.SMTPServerDisconnected,
            ),
        )

    def _send_n8n(self, event: ConfirmedIncidentEvent, evidence_url: str) -> str:
        webhook_url = self._settings.n8n_webhook_url
        if not webhook_url:
            raise RuntimeError("n8n webhook URL is not configured")
        try:
            response = httpx.post(
                webhook_url,
                json={
                    **event.model_dump(mode="json"),
                    "evidence_url": evidence_url,
                },
                timeout=10.0,
            )
        except httpx.HTTPError:
            raise NotificationDeliveryError("n8n webhook request failed", True) from None
        if not response.is_success:
            raise NotificationDeliveryError(
                f"n8n webhook rejected the event (HTTP {response.status_code})",
                response.status_code == 429 or response.status_code >= 500,
            )
        return "accepted"

    def _send_email(
        self,
        event: ConfirmedIncidentEvent,
        evidence_path: Path | None,
        evidence_url: str,
    ) -> None:
        detection = max(event.detections, key=lambda item: item.confidence)
        self._email.send_incident(
            label=detection.label,
            confidence=detection.confidence,
            video_name=f"camera:{event.camera_id}",
            timestamp_seconds=event.timestamp_seconds,
            evidence_path=str(evidence_path) if evidence_path else None,
            evidence_url=evidence_url,
        )


class ReportGenerator(Protocol):
    def generate(self, incident_id: str) -> None: ...


class IncidentEventHandler:
    def __init__(
        self,
        repository: IncidentRepository,
        notifier: IncidentNotifier,
        notification_executor: Executor,
        report_executor: Executor,
        report_generator: ReportGenerator | None,
        cooldown_seconds: int = 0,
        event_broker: EventBroker | None = None,
    ) -> None:
        self._repository = repository
        self._notifier = notifier
        self._notification_executor = notification_executor
        self._report_executor = report_executor
        self._report_generator = report_generator
        self._cooldown_seconds = cooldown_seconds
        self._event_broker = event_broker

    def handle(self, event: ConfirmedIncidentEvent, evidence_path: Path | None) -> None:
        inserted = self._repository.ingest_event(
            event.model_dump(mode="json"),
            evidence_path,
            self._cooldown_seconds,
        )
        if not inserted:
            logger.info("Ignoring duplicate event %s", event.event_id)
            return
        if self._event_broker is not None:
            strongest = max(event.detections, key=lambda item: item.confidence)
            self._event_broker.publish(
                "incident_created",
                {
                    "incident_id": str(event.event_id),
                    "camera_id": event.camera_id,
                    "label": strongest.label,
                    "confidence": strongest.confidence,
                    "occurred_at": event.occurred_at.isoformat(),
                },
            )
        self._notification_executor.submit(self._send_notification, event, evidence_path)
        if self._report_generator is not None:
            self._report_executor.submit(self._generate_report, str(event.event_id))

    def retry(
        self,
        event: ConfirmedIncidentEvent,
        evidence_path: Path | None,
        channels: set[str] | None = None,
    ) -> None:
        self._notification_executor.submit(
            self._send_notification,
            event,
            evidence_path,
            channels,
        )

    def _send_notification(
        self,
        event: ConfirmedIncidentEvent,
        evidence_path: Path | None,
        channels: set[str] | None = None,
    ) -> None:
        try:
            if channels is None:
                self._notifier.notify(event, evidence_path)
            else:
                self._notifier.notify(event, evidence_path, channels)
            if self._event_broker is not None:
                logs = self._repository.get_notification_logs(str(event.event_id))
                latest = logs[-1] if logs else None
                self._event_broker.publish(
                    "notification_updated",
                    {
                        "incident_id": str(event.event_id),
                        "channel": latest["channel"] if latest else "none",
                        "status": latest["status"] if latest else "unknown",
                    },
                )
        except SQLAlchemyError:
            logger.exception("Could not record notification state for %s", event.event_id)

    def _generate_report(self, incident_id: str) -> None:
        try:
            self._report_generator.generate(incident_id)
            if self._event_broker is not None:
                self._event_broker.publish(
                    "report_updated", {"incident_id": incident_id, "status": "ready"}
                )
        except (
            OSError,
            RuntimeError,
            ValueError,
            httpx.HTTPError,
            ValidationError,
            SQLAlchemyError,
        ):
            logger.exception("Could not generate incident report for %s", incident_id)
            if self._event_broker is not None:
                self._event_broker.publish(
                    "report_updated", {"incident_id": incident_id, "status": "failed"}
                )


class MqttRuntime:
    def __init__(
        self,
        settings: Settings,
        event_handler: IncidentEventHandler,
        evidence_dir: Path,
    ) -> None:
        self._settings = settings
        self._event_handler = event_handler
        self._evidence_dir = evidence_dir
        self._connected = threading.Event()
        self._subscribed = threading.Event()
        self._client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id=settings.mqtt_client_id,
            protocol=mqtt.MQTTv311,
        )
        if settings.mqtt_username:
            self._client.username_pw_set(settings.mqtt_username, settings.mqtt_password)
        self._client.on_connect = self._on_connect
        self._client.on_subscribe = self._on_subscribe
        self._client.on_message = self._on_message

    def start(self) -> None:
        self._client.connect(self._settings.mqtt_host, self._settings.mqtt_port, keepalive=60)
        self._client.loop_start()
        if not self._connected.wait(timeout=10):
            self._client.loop_stop()
            raise ConnectionError(
                f"Could not connect to MQTT broker at "
                f"{self._settings.mqtt_host}:{self._settings.mqtt_port}"
            )
        if not self._subscribed.wait(timeout=10):
            self.stop()
            raise TimeoutError(f"Could not subscribe to MQTT topic {self._settings.mqtt_topic}")

    def stop(self) -> None:
        self._client.disconnect()
        self._client.loop_stop()

    def publish(self, event: ConfirmedIncidentEvent, evidence_path: Path) -> None:
        self._upload_evidence(event, evidence_path)
        topic = f"fire/alerts/{quote(event.camera_id, safe='')}"
        info = self._client.publish(topic, event.model_dump_json(), qos=1, retain=False)
        info.wait_for_publish(timeout=10)
        if not info.is_published():
            raise TimeoutError(f"MQTT publish was not acknowledged for incident {event.event_id}")

    def _upload_evidence(self, event: ConfirmedIncidentEvent, evidence_path: Path) -> None:
        headers = (
            {"Authorization": f"Bearer {self._settings.internal_api_token}"}
            if self._settings.internal_api_token
            else {}
        )
        url = (
            f"{self._settings.internal_api_base_url.rstrip('/')}"
            f"/api/v1/incidents/{event.event_id}/evidence"
        )
        with evidence_path.open("rb") as evidence:
            response = httpx.post(
                url,
                headers=headers,
                files={"file": (evidence_path.name, evidence, "image/jpeg")},
                timeout=20.0,
            )
        response.raise_for_status()

    def _on_connect(self, client, userdata, flags, reason_code, properties) -> None:
        if reason_code.is_failure:
            logger.error("MQTT connection rejected: %s", reason_code)
            return
        client.subscribe(self._settings.mqtt_topic, qos=1)
        self._connected.set()

    def _on_subscribe(self, client, userdata, mid, reason_code_list, properties) -> None:
        if any(reason_code.is_failure for reason_code in reason_code_list):
            logger.error("MQTT subscription rejected for %s", self._settings.mqtt_topic)
            return
        self._subscribed.set()

    def _on_message(self, client, userdata, message) -> None:
        try:
            event = ConfirmedIncidentEvent.model_validate_json(message.payload)
            evidence_path = self._evidence_dir / "events" / f"{event.event_id}.jpg"
            self._event_handler.handle(
                event,
                evidence_path if evidence_path.is_file() else None,
            )
        except (ValidationError, ValueError, SQLAlchemyError, OSError):
            logger.exception("Could not process MQTT message on topic %s", message.topic)
