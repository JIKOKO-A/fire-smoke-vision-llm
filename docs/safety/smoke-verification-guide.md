# Smoke Candidate Verification Guide

Early smoke detection (`fumée`, `détection de fumée`) is critical because visible smoke often
appears before open flames, but smoke is also easily confused with benign atmospheric effects.

## Verification Checklist

1. Review the multi-frame sequence (`3/5` or configured confirmation window) and scrub the video
   timeline around the incident timestamp to check whether the plume is rising, expanding, or
   persisting across frames.
2. Check for common benign lookalikes before escalating as a confirmed fire: cooking steam
   (`vapeur`), HVAC condensation, outdoor fog or mist (`brouillard`), dust clouds, or exhaust.
3. If the source of the smoke cannot be immediately confirmed as harmless, follow the site's
   approved safety inspection and emergency escalation procedure (`procédure de sécurité`).
4. When both `fire` and `smoke` classes appear on the same camera, prioritize immediate escalation
   according to the fire escalation SOP.

## Limitations

- Smoke opacity and pixel confidence do not measure toxicity, carbon monoxide levels, or air
  quality. Never enter a smoke-filled area to verify a camera alert.
