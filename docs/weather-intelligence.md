# HGA weather intelligence (MeteoAlarm, Beograd)

Official warnings only. The CAP message from RHMZ via MeteoAlarm is the source
of truth; HGA never changes its meaning and never controls a device because of
a warning.

## Data flow

```
MeteoAlarm CAP feed (Serbia, every 5 min, no key)
  -> Collector (weather_intel.py)
  -> Parser (weather_core.parse_feed: CAP -> normalised warning, Europe/Belgrade)
  -> Memory (HA storage: identifier, references, level, onset, expires, status)
  -> Decision engine (weather_core.evaluate)
       new / escalation / deescalation / extended / shortened / changed /
       started / cancelled / ended / removed
  -> event hga_weather_warning
       -> Telegram automation
       -> Echo Show automation (storm / storm wind only, once per occurrence)
  -> sensors + dashboard "HGA Vreme"
```

## Region

Beograd = EMMA_ID `RS003` (checked against the national feed; Serbia uses
EMMA_ID codes, not polygons). More regions: add them to `DEFAULT_REGIONS` in
`weather_core.py`. Warnings for other regions are never reported as Beograd.

## Entities and services

- `sensor.hga_upozorenje_rs003`: highest level (`žuto`, `narandžasto`,
  `crveno`), `nema upozorenja`, or `nepoznato` when the source is down.
  Attributes: `warnings` (list), `count`, `level`, `text`, `source_ok`.
- `sensor.hga_meteoalarm_izvor`: `ok` or `greška`.
- `home_generative_agent.weather_warnings_refresh`: fetch now.
- `home_generative_agent.weather_warnings_simulate`: run test data through the
  parser and engine. No entities, memory or notifications are touched.
- Event `hga_weather_warning` (data: `kind`, `region`, `emma_id`, `priority`,
  `text`, `baseline`, `warning{...}`).

If the feed is unreachable the answer is "Trenutno ne mogu da proverim zvanična
meteorološka upozorenja.", never "no danger".

## Installed with the integration (`weather/weather.yaml`)

- Automation `hga_vreme_echo_oluja_vetar`: one spoken announcement per new
  thunderstorm or wind warning on the Echo Show 5. Yellow warnings between
  22:00 and 07:00 wait until 08:00; orange and red are spoken at once.
- Automation `hga_vreme_telegram`: short Telegram message for every change,
  red/orange/yellow marked, with outdoor temperature and humidity and indoor
  PM2.5. It uses `notify.dusan_bodiroga`; change the entity in
  `weather/weather.yaml` for another chat.
- Script `vremenska_upozorenja_beograd`: "Kakvo je upozorenje za Beograd?"
  Expose it to the voice assistant (and add it to the always-included tools,
  HGA honours the first 16).

## Testing

`tests/custom_components/home_generative_agent/test_weather_core.py` (13 tests,
sample data only). Live: call `weather_warnings_simulate` with a test feed.
Never publish a fake official warning in production.

## Rollback

Disable or remove the three items above and delete
`.storage/home_generative_agent_weather_memory`. Installing a version without
`weather_intel.py` removes the sensors on the next restart.
