# Telegram notification setup

## Existing notification path

The FastAPI runtime processes the live meter and pole snapshots in `api/main.py`. When `SMARTGRID_ENABLE_ALERTS=1`, it passes detected theft and pole tamper rows to `src/alert_engine.py`. Telegram sends are made with the Bot API `sendMessage` method. Inspectors are loaded from the inspector registry and receive only alerts whose area matches their assigned area. Inspector accounts already store their individual Telegram chat IDs and receive a welcome message when created.

## Role-specific delivery

- **Admin:** receives a short live summary with meter, theft, anomaly, pole tamper, and active area counts. `SMARTGRID_TELEGRAM_ADMIN_SUMMARY_INTERVAL` limits summary frequency (default 300 seconds). `SMARTGRID_TELEGRAM_ADMIN_CHAT_ID` is the dedicated destination; `SMARTGRID_TELEGRAM_CHAT_ID` remains a fallback.
- **Inspectors:** receive area-matched theft/pole alerts with meter or pole identifiers. When enabled, the current meter/theft map is attached as an HTML document that can be opened in a browser.
- **Clients:** add the client's Telegram chat ID in Federated Clients → Create Client. The client receives only alerts whose area matches its configured location or region.

## Configure credentials

Create a Telegram bot with BotFather and copy its token into `SMARTGRID_TELEGRAM_BOT_TOKEN` in the ignored local `.env` file. Each recipient must start the bot first; obtain the recipient chat ID from the bot's updates and set the admin ID in `SMARTGRID_TELEGRAM_ADMIN_CHAT_ID`. Inspector IDs are entered when creating an inspector; client IDs are entered when creating a client. Do not commit the real `.env` or bot token.

Set `SMARTGRID_ENABLE_ALERTS=1` to enable notifications. `SMARTGRID_TELEGRAM_SEND_HEATMAP=1` controls map attachments to inspectors. Restart/reload the API after changing environment values. If the token or recipient IDs are blank, Telegram delivery is skipped; blank placeholders are not working credentials.
