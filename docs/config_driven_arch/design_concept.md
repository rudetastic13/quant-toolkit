# Configuration-driven applications

**Status — deferred design concept.** The API and YAML below are sketches. Product
consolidation, calibration and the [pricing graph](../rates-architecture-plan.md#16-delivery-plan)
can proceed independently.

Ship one toolkit that runs a demo out of the box and can also power a client application
limited to its own markets and products. A client should be able to add a rate index
that follows existing conventions by editing YAML, without changing Python or waiting
for a library release.

## Application startup

With no setup, use the bundled configuration. An application can select a configuration
on a local or shared drive before constructing products or markets.

```python
from quant_toolkit import app

app.configure("/shared/client-a/quant_toolkit.yaml")
```

The application file can point to separate calendar, index, product and curve files.
Resolve relative paths from that file so a client can move the whole directory.

| Mode | Behavior |
| --- | --- |
| Default | Load the bundled definitions through the same loader clients use. |
| Extend | Start with the bundle and add definitions or explicitly override named entries. |
| Replace | Load only the selected definitions. Reject unsupported products, indices and funding keys without falling back to the bundle. |

A USD swaps application could use **replace** to enable only its swap conventions,
indices, calendars and curves. Validate their dependencies together at startup.
An explicitly requested file that cannot be read should produce a configuration error.

## What belongs in configuration

| Definition | Example identifier | Settings |
| --- | --- | --- |
| Calendar | `client_ny` | Week mask, holiday rules, observance and one-off closures |
| Index family | `USD.CLIENT-TERM` | Published tenors, day count, fixing calendar, fixing type and publication lag |
| Product conventions | Swap on `USD.CLIENT-TERM` | Spot lag, leg frequencies, rate kind, day counts and date adjustments |
| Projection curve | `USD.CLIENT-TERM.3M` | Interpolation, extrapolation, optional base curve and funding aliases |
| Discount key | `USD.STDCSA` | Which curve provides discounting for that funding identifier |

For example, a client could add this family to its index file once `client_ny` is defined.

```yaml
USD.CLIENT-TERM:
  tenors: [1M, 3M, 6M]
  day_count_method: Actual360
  fixing_calendar: client_ny
  publication_lag: 1BD
```

Family lookup uses `CCY.INDEX`. In a [curve key](../../packages/finance/src/quant_toolkit/finance/conventions/keys.py),
`CCY.INDEX.TENOR` means projection and `CCY.FID` means discounting. The family above
supports a 3M projection and rejects 2M. Choosing a different interpolation scheme for
that curve leaves the underlying index unchanged.

Calendar files compose named rules and explicit dates. For genuinely new holiday logic,
an application can register a Python rule and reference it by name. Accept toolkit
`Date` or Python `datetime.date` results and normalize them to `Date` at the boundary.

## Runtime boundaries

- Load YAML once and collect validation errors with file and field paths. Resolve names
  to typed objects such as `IndexFamily`, `MarketConventions` and `CurveDefinition`.
  Keep scheduling, defaulting rules, financial formulas and solvers in Python.
- Provide an application default while allowing independent configurations for tests,
  multiple clients and historical replay. Keep each valuation bound to one configuration.
  Scope registries and cached calendar tables accordingly. Today's [calendar singleton](../../packages/finance/src/quant_toolkit/finance/dates/calendars/__init__.py)
  and [shared convention registry](../../packages/finance/src/quant_toolkit/finance/conventions/convention_registry.py)
  need particular care here.
- Keep file access and configuration parsing outside pricing and risk execution.
  Record the effective configuration version alongside the toolkit version and market
  snapshot so a valuation can be reproduced.

Later, the same application setup could select market data connectors and reference
credentials held by a secret provider. Keep credential values out of configuration files
and replay records.
