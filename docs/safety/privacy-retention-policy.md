# Camera Privacy, Access Control, and Media Retention Policy

Uploaded videos, live camera frames, and annotated evidence JPEGs may capture identifiable people
or private spaces (`vie privée`, `données personnelles`, `confidentialité`).

## Access Control and Network Boundaries

- Keep the sample Docker Compose stack bound to `localhost` during educational demonstrations.
- Set a strong `API_ACCESS_TOKEN` in the private `.env` file to require Bearer authentication on
  `/api/v1/*` endpoints, and never commit `.env`, API tokens, or Telegram credentials to Git.
- Before any non-localhost deployment, enable HTTPS/TLS, configure MQTT broker authentication
  (`MQTT_USERNAME` / `MQTT_PASSWORD` with `allow_anonymous false` in Mosquitto), and restrict
  network access.
- Background IP/RTSP stream URLs must use `rtsp://`, `rtsps://`, `http://`, or `https://`; any
  embedded password is redacted from API responses.

## Media Retention and Cleanup

- The application does **not** automatically delete uploaded videos or evidence images.
- Operators should define a retention period (`durée de rétention`, `suppression des médias`) and
  preview expired files first with:
  `docker compose exec -T api python scripts/purge_media.py --older-than-days 30`
- Pass `--apply` only after verifying the listed files. Media cleanup deletes video/JPEG files
  only; incident metadata, triage notes, and notification logs remain preserved in PostgreSQL.
