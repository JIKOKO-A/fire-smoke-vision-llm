# Fire and Flame Escalation Procedure (SOP)

When the detector reports a confirmed fire or flame candidate (`feu`, `flamme`, `incendie`), treat
the alert as a signal requiring immediate human visual verification.

## Immediate Operator Actions

1. Inspect the annotated evidence image and video timeline immediately to confirm whether visible
   flames or glowing combustion are present in the camera field of view.
2. If any real fire or immediate danger is observed—or if visibility is obstructed and risk cannot
   be ruled out—activate the facility's approved fire alarm system, follow the organization's
   emergency evacuation procedure (`procédure d'évacuation d'urgence`), and contact local emergency
   services right away.
3. Never delay emergency escalation waiting for an LLM summary, Ollama report, or secondary
   software check. The notification path is intentionally separated from GenAI reporting.
4. Record the verification outcome in the dashboard triage panel (`confirmed` or `false_alarm`)
   with a short note after the situation is safe and handled.

## Scope Limits

- Computer-vision bounding boxes show only visual flame candidates, not heat intensity, fire cause,
  structural damage, or whether people are present.
- This prototype does not trigger sprinklers, suppression hardware, or certified alarm panels.
