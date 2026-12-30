# Prototype limitations and general safety

This project is an educational prototype. It is not a certified fire alarm, does not replace
approved detection equipment, and must not be used as the sole basis for emergency decisions.

If a person observes a possible fire or other immediate danger, they should follow the
organization's approved emergency procedures and contact local emergency services. The
computer-vision output is only a candidate signal and can be missed or incorrectly detected.

The detector output records visual class labels, confidence values, frame positions, and
timestamps. It does not establish a fire's cause, severity, temperature, occupancy, or whether
anyone is in danger. Generated reports and assistant answers must preserve those limitations.

Video evidence may contain personal or sensitive information. Restrict access, use an appropriate
retention period, and do not expose evidence endpoints to a public network without authentication.
