# Homeward 1.0.1 — release notes

1.0.1 is a bug-fix release from the first week of 1.0.0 on a real setup. Nothing to do
when updating: the stored data, the configuration and the entities are unchanged.

## Fixes

- **ETA right after leaving.** When the first GPS fix after leaving a place said
  "approaching" but there was no speed yet (a phone that reports rarely), `returning`
  turned on but the ETA stayed the habit one, often most of an hour too late with the person
  a few kilometres away. The ETA now comes from the distance at a typical approach
  speed (27.5 km/h, the middle of the `approach` class), with a wider uncertainty; it
  shows in `eta_position`, `eta_source: gps` and `sensor.house_next_arrival`. The
  reason has the new `assumed_speed_kmh`.
- **A clear approach at an unusual time.** With a low habit probability, a steady
  approach at road speed due home within the horizon could stay under the
  `returning` threshold all the way home. For such an approach (measured, at least
  15 km/h, ETA within the horizon) a low habit now counts three quarters in the fusion; the
  GPS cell keeps its learnt calibration, so a person whose approaches often end in a
  drive-by still gets a lower probability. The reason has the new `kinematic_floor`.
- **GPS jitter is not an approach.** A slow drift of the position (under 15 km/h) that
  is within the fixes' own noise, as with a phone indoors, is now "still" instead of
  "approaching slowly"; a real walk home is still an approach.
- **Home Assistant 2027.12.** The import of a Home Return Predictor setup used the
  deprecated `UNDEFINED` alias (warning at every start since Home Assistant 2026.12,
  removed in 2027.12). It now uses `Undefined` where available. The minimum Home
  Assistant stays 2026.1.0.
