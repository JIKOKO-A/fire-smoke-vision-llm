# False-Alarm Triage and Threshold Tuning Guide

Operators should triage reviewed incidents in the dashboard to track real-world precision and
false-alarm rate (`taux de faux positifs`, `fausse alerte`).

## Common False-Positive Sources

- Bright sunlight reflections, sunset glare, vehicle headlights, welding sparks, orange/red signs,
  and warm indoor lighting can mimic flame detections.
- Steam, fog, clouds, dust, and low-light sensor noise can mimic smoke detections.

## Mitigation Workflow

1. Mark verified false positives as `false_alarm` in the Visual Inspector with a brief note
   describing the visual confounder (for example: `sunset reflection on window` or `kettle steam`).
2. For fixed cameras or live webcam feeds with a recurring background distractor (such as a bright
   window or lamp), draw a **Watch Zone (ROI)** (`zone de surveillance`) so detections outside the
   monitored region do not trigger alerts.
3. Adjust the confidence threshold (`seuil de confiance`) or temporal confirmation window
   (`CONFIRMATION_WINDOW`, `MIN_POSITIVE_FRAMES`) only on dedicated validation footage—never tune
   thresholds on the final held-out evaluation clips.
4. Export reviewed incidents as CSV/JSON to build hard-negative evaluation sets for future model
   retraining.
