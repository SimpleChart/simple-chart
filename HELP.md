# Simple Chart Help Guide

Simple Chart is designed to be simple and easy to use; no cruft or complicated UI. It runs natively on Linux, macOS and Windows, is fully extensible and customizable, and its FREE.
Extensible because it comes equipped with a robust Indicator and Tool API so you can build your own custom indicators and tools. The API is built specifically to facilitate agentic coding with your AI platform of choice.
Customizable because the application is source-available and you are free to clone and change it to suite your personal preference. This charting app allows you to customize literally everything; just tell your agent what you want and set it loose.


## Chart Navigation

### Mouse Navigation

With a mouse:

- Drag left or right in the chart to move through time.
- Use the mouse wheel over the chart to expand or compact the visible time
  range.
- Drag the price axis on the right side of the price chart to adjust vertical
  perspective.

The mouse wheel is best for quick horizontal zooming. If the candles become too
flat or too tall, use the price axis rather than trying to fix the view with
more horizontal zoom.

### Trackpad Navigation

With a trackpad:

- Use a two-finger horizontal pan to move backward or forward through time.
- Pinch fingers together to compact the chart and show more candles.
- Spread fingers apart to expand the chart and show fewer candles in more
  detail.
- Keep horizontal gestures horizontal. Small diagonal movement can feel like a
  combined navigation gesture, especially during fast chart review.

Trackpad gestures are best for smooth navigation. Use deliberate, moderate
gestures rather than very fast pinches or flicks when you want precise control.

### Vertical Perspective

The horizontal axis controls time. The vertical axis controls price
perspective.

When you pan across time or change the number of visible candles, the visible
price range may no longer be ideal for the section you are studying. Candles can
look flattened when the vertical range is too wide, or cramped when the range is
too tight.

Use the right-side price axis to correct this:

- Drag on the price axis to make candles taller or shorter.
- Adjust the vertical perspective after moving to a different section of the
  chart.
- Use `Ctrl+r` when you want to return to the default view.

This is intentional: time navigation and price perspective are separate
controls. Horizontal gestures should answer "how much time do I want to see?"
The price axis should answer "how tall should price movement look?"

### Shortcuts

- `Ctrl+r`: Reset the chart view
- `Ctrl+g`: Go to a specific date
- `Enter`: Commit a multi-point drawing (such as Poly-Line)
- `Esc`: Cancel an in-progress drawing or drag, or deactivate the active drawing tool

Use `Esc` when an in-progress drawing or drag operation should be abandoned.

## Timeframes

Simple Chart supports `5m`, `15m`, `30m`, `39m`, `65m`, daily, and weekly
views.

The `39m` and `65m` timeframes are built for stocks and align to the local
session open. They are aggregated intraday views that divide a stock trading
session into equal chunks of time, and are disabled on futures, crypto,
currencies, and other non-stock symbols.

Use **Settings > UI > Chart time** to show intraday timestamps in local time or the symbol's market time.

## Indicators

Simple Chart indicators are designed to preserve higher-timeframe context while
you inspect lower-timeframe detail. An indicator's period counts one of two
things:

- **Days** counts trading days, so it means the same thing on every timeframe.
  Daily SMA 5 uses five trading days, even on an intraday chart. These
  indicators have "Daily" in their names. A futures day starts at 6 p.m.
  Eastern. Crypto pairs quoted in USD, EUR, GBP, JPY, CAD or AUD use UTC days,
  including weekends. Supported foreign stocks and indexes use exchange-local
  days. Currencies use London days. Symbols with unknown hours use Eastern time.
- **Bars** counts the candles on the chart, so the span changes when you switch
  timeframes. Twenty bars is 20 days on a daily chart and 100 minutes on a 5m
  chart.

You can use both kinds on the same chart.

If the provider's daily candle is missing after a session ends, Simple Chart
can build a temporary candle from complete 5m data. The Daily chart, day-based
indicators, and pivots use it until the provider's daily candle arrives.

### Daily Simple Moving Average

The Daily Simple Moving Average is calculated from daily closes. On an intraday
chart, the line moves gradually toward today's value during the session. At
each day's close it matches the Daily chart when the closing prices agree. On
futures they can differ, because the daily close is often not the last price
traded.

For example, `50` Days is a 50 trading-day average whether you are viewing daily
candles or a 5m chart.

### Simple Moving Average

The Simple Moving Average uses the closes of the candles on the chart. On the
Daily chart it is the same line as a Daily Simple Moving Average of the same
length; on other timeframes the two differ.

### Daily EMA and Daily RSI

The Daily Exponential Moving Average and the Daily Relative Strength Index (RSI)
count trading days in the same way as the Daily Simple Moving Average.

### Smooth Intraday

Smooth Intraday blends the line gradually from the previous day's value to
today's over the session. It is on by default for Daily SMA and off by default
for Daily EMA. You can change it for each line in Configure. With it off, each
candle's close stands in for that day's close, so the line can step when a new
day begins.

Futures blend from 6 p.m. to 5 p.m. Eastern and crypto blends over the UTC day.
If several dates roll into one daily candle, the blend spans those dates.

### Daily Pivot Points

Daily Pivot Points are calculated from prior **daily** price action and then
displayed on the active chart. The levels stay the same when you switch between
daily and intraday timeframes. They are not drawn on weekly charts.

Available methods include standard, Fibonacci, and Camarilla pivots.

### 5-Day Moving Average

The chart opens with this line on intraday and daily timeframes. On intraday
charts, it averages five trading sessions' worth of bar closes. The window
counts bars, so a half day can make it reach back further. On the daily chart,
it averages the last five daily closes.

Shading is off by default. Turn on Show Shading in Configure to shade the
area between the close and the line. Shading is green when the close is above
a rising line and red when it is below a falling line. Yellow covers the other
cases, including a flat line or a close on the line.

In Configure, you can also change the line color, width, and style, change the
up, mixed, and down colors, and set Shading Opacity as a percentage.

### Anchored VWAP

Anchored VWAP starts from a specific point in time that you choose on the chart.

The anchor is stored as a timestamp, not as "bar number 120" or another
timeframe-specific location. When you switch timeframes, the AVWAP resolves that
same timestamp onto the new chart.

This makes AVWAP useful for marking events such as earnings, news reactions,
breakouts, major lows, or major highs, then reviewing that same anchor across
daily and intraday views.

### 5-Day Marker

5-Day Marker places a vertical marker five trading days before the newest bar
on the chart to help highlight recent swing structure across daily and intraday
timeframes.


## Drawing Tools

Drawing tools are for visual markup while reviewing a symbol. Open the **Tools**
palette from the chart toolbar to select a tool:

- **Horizontal Line** marks a price level across the chart with a matching price
  axis tag.
- **Vertical Line** marks a specific point in time.
- **Trend Line** connects two clicked chart points with a straight line segment.
- **Poly-Line** draws a multi-segment path across clicked points; press `Enter`
  to finish.
- **Fibonacci Retracement** marks a move between two points and displays
  configurable retracement levels.
- **Erase** removes all drawings on the current chart that do not persist across
  sessions when you click the chart.

Right-click any placed drawing to configure or remove it. Use `Esc` to cancel an
in-progress drawing or leave the active tool.

## Practical Workflow

1. Start with daily or weekly to identify the larger structure.
2. Add the day-based indicators that define your review context.
3. Switch to an intraday timeframe to inspect the same levels in detail.
4. Use horizontal navigation to choose the amount of time visible.
5. Use the price axis to tune candle height.
6. Reset the view with `Ctrl+r` when the chart becomes hard to read.
