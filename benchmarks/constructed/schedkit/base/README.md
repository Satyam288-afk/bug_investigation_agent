# schedkit

Small scheduling helpers.

* `parse_duration("1h30m")` -> seconds (float). Units: d, h, m, s, ms.
* `business_days_between(a, b)` -> number of weekdays (Mon-Fri) in the half-open range [a, b).
* `daterange(start, end, step_days=1)` -> dates from start to end **inclusive**.
* `next_occurrence(after, weekday, hour, minute)` -> next datetime strictly after `after`.
