# Vendored TIDES table schemas

Copied unmodified from https://github.com/TIDES-transit/TIDES `spec/` at commit
`d887d42ce081f3fb6155664a3c486101d62ec52b`, which is the latest commit touching
`spec/` as of 2026-12-01. TIDES is licensed under Apache-2.0.

`converters/schema.py` reads these files to get the field types, required
fields, primary keys and enumerations it validates against. To move to a newer
spec, replace the files and update the commit above. Any column the converters
emit that the new spec drops will then fail at import.
