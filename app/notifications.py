import smtplib
from email.message import EmailMessage
from pathlib import Path

import httpx

from app.config import Settings
from app.contracts import ConfirmedIncidentEvent


class NotificationDeliveryError(RuntimeError):
    def __init__(self, message: str, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


class EmailNotifier:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def send_incident(
        self,
        *,
        label: str,
        confidence: float,
        video_name: str,
        timestamp_seconds: float,
        evidence_path: str | None,
        evidence_url: str,
    ) -> None:
        if not self._settings.email_alerts_enabled:
            return

        message = EmailMessage()
        message["Subject"] = f"Fire/smoke detection alert: {label}"
        message["From"] = self._settings.smtp_from
        message["To"] = self._settings.alert_email_to
        message.set_content(
            "A fire/smoke candidate was confirmed by the video analysis prototype.\n\n"
            f"Type: {label}\n"
            f"Confidence: {confidence:.3f}\n"
            f"Video: {video_name}\n"
            f"Video timestamp: {timestamp_seconds:.2f} seconds\n"
            f"Evidence: {evidence_url}\n\n"
            "This is an experimental alert, not a certified fire alarm."
        )
        if evidence_path is not None and Path(evidence_path).is_file():
            message.add_attachment(
                Path(evidence_path).read_bytes(),
                maintype="image",
                subtype="jpeg",
                filename=Path(evidence_path).name,
            )

        with smtplib.SMTP(self._settings.smtp_host, self._settings.smtp_port, timeout=15) as smtp:
            smtp.starttls()
            if self._settings.smtp_username:
                smtp.login(self._settings.smtp_username, self._settings.smtp_password or "")
            smtp.send_message(message)


class TelegramNotifier:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def send_incident(
        self,
        event: ConfirmedIncidentEvent,
        evidence_url: str,
        evidence_path: Path | str | None = None,
    ) -> None:
        token = self._settings.telegram_bot_token
        chat_id = self._settings.telegram_chat_id
        if not token or not chat_id:
            raise RuntimeError("Telegram alert credentials are not configured")

        detections = ", ".join(
            f"{detection.label}: {detection.confidence:.1%}" for detection in event.detections
        )
        message = (
            "Fire/smoke candidate confirmed (prototype alert)\n"
            f"Camera: {event.camera_id}\n"
            f"Occurred at: {event.occurred_at.isoformat()}\n"
            f"Detections: {detections}\n"
            f"Confirmed frames: {event.decision.positive_frames}/"
            f"{event.decision.window_frames}\n"
            f"Evidence: {evidence_url}\n"
            "Not a certified fire alarm."
        )
        photo_file = Path(evidence_path) if evidence_path is not None else None
        try:
            if photo_file is not None and photo_file.is_file():
                photo_bytes = photo_file.read_bytes()
                response = httpx.post(
                    f"https://api.telegram.org/bot{token}/sendPhoto",
                    data={"chat_id": chat_id, "caption": message[:1024]},
                    files={"photo": (photo_file.name, photo_bytes, "image/jpeg")},
                    timeout=httpx.Timeout(25.0, connect=10.0),
                )
            else:
                response = httpx.post(
                    f"https://api.telegram.org/bot{token}/sendMessage",
                    json={"chat_id": chat_id, "text": message},
                    timeout=httpx.Timeout(15.0, connect=10.0),
                )
        except httpx.HTTPError as exc:
            raise NotificationDeliveryError(
                f"Telegram Bot API request failed ({type(exc).__name__})", True
            ) from None
        if not response.is_success:
            raise NotificationDeliveryError(
                f"Telegram Bot API rejected the message (HTTP {response.status_code})",
                response.status_code == 429 or response.status_code >= 500,
            )
