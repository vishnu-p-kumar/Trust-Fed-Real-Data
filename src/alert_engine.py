from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import os
import smtplib
from email.message import EmailMessage
from typing import Any

import pandas as pd
import requests

from login import ensure_users_file

TELEGRAM_ALERT_COOLDOWN = timedelta(seconds=30)
_telegram_last_sent_at: dict[str, datetime] = {}
_telegram_last_message: dict[str, str] = {}
_telegram_last_heatmap_sent_at: dict[str, datetime] = {}
_telegram_client_last_sent_at: dict[str, datetime] = {}
_telegram_client_last_message: dict[str, str] = {}
_telegram_admin_last_sent_at: datetime | None = None
POLE_TAMPER_ALERT_THRESHOLD = 0.7
TELEGRAM_CLIENT_ALERT_COOLDOWN = timedelta(seconds=60)


def _validate_telegram_response(response: requests.Response) -> None:
    response.raise_for_status()
    if not hasattr(response, "json"):
        return
    payload = response.json()
    if payload.get("ok", False):
        return
    description = str(payload.get("description") or "Telegram API rejected the message.")
    raise RuntimeError(description)


def _send_telegram_text(chat_id: str, text: str, *, token: str | None = None) -> None:
    active_token = str(token or os.getenv("SMARTGRID_TELEGRAM_BOT_TOKEN") or "").strip()
    if not active_token:
        raise RuntimeError("SMARTGRID_TELEGRAM_BOT_TOKEN is not configured in the running API process.")
    clean_chat_id = str(chat_id or "").strip()
    clean_text = str(text or "").strip()
    if not clean_chat_id:
        raise RuntimeError("Telegram chat ID is missing for the target recipient.")
    if not clean_text:
        raise RuntimeError("Telegram message text cannot be empty.")
    try:
        response = requests.post(
            f"https://api.telegram.org/bot{active_token}/sendMessage",
            json={"chat_id": clean_chat_id, "text": clean_text},
            timeout=10,
        )
    except requests.RequestException as error:
        raise RuntimeError(str(error).replace(active_token, "[redacted]")) from None
    _validate_telegram_response(response)


def _send_telegram_heatmap(chat_id: str, path: str | Path, caption: str, *, token: str) -> None:
    heatmap_path = Path(path)
    if not heatmap_path.is_file():
        return
    active_token = str(token or os.getenv("SMARTGRID_TELEGRAM_BOT_TOKEN") or "").strip()
    try:
        with heatmap_path.open("rb") as heatmap:
            response = requests.post(
                f"https://api.telegram.org/bot{active_token}/sendDocument",
                data={"chat_id": str(chat_id), "caption": str(caption)[:900]},
                files={"document": (heatmap_path.name, heatmap, "text/html")},
                timeout=30,
            )
    except requests.RequestException as error:
        raise RuntimeError(str(error).replace(active_token, "[redacted]")) from None
    _validate_telegram_response(response)


def send_admin_telegram_summary(summary: dict[str, Any]) -> dict[str, Any]:
    global _telegram_admin_last_sent_at
    token = str(os.getenv("SMARTGRID_TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = str(os.getenv("SMARTGRID_TELEGRAM_ADMIN_CHAT_ID") or os.getenv("SMARTGRID_TELEGRAM_CHAT_ID") or "").strip()
    if not token or not chat_id:
        return {"provider": "telegram", "status": "skipped", "detail": "Configure SMARTGRID_TELEGRAM_BOT_TOKEN and SMARTGRID_TELEGRAM_ADMIN_CHAT_ID."}
    now = datetime.now(timezone.utc)
    interval = max(int(os.getenv("SMARTGRID_TELEGRAM_ADMIN_SUMMARY_INTERVAL", "300")), 30)
    if _telegram_admin_last_sent_at and (now - _telegram_admin_last_sent_at).total_seconds() < interval:
        return {"provider": "telegram", "status": "throttled"}
    timestamp = str(summary.get("timestamp") or "Live")
    text = (
        f"Grid operations · {timestamp}\n"
        f"Meters: {summary.get('meters', 0)} | Theft: {summary.get('theft', 0)} | "
        f"Anomalies: {summary.get('anomalies', 0)} | Pole tamper: {summary.get('pole_tamper', 0)}\n"
        f"Areas active: {summary.get('areas', 0)}"
    )
    _send_telegram_text(chat_id, text, token=token)
    _telegram_admin_last_sent_at = now
    return {"provider": "telegram", "status": "sent", "recipients": 1, "count": 1}


def _telegram_status_recipients() -> list[str]:
    fallback_chat_id = str(os.getenv("SMARTGRID_TELEGRAM_ADMIN_CHAT_ID") or os.getenv("SMARTGRID_TELEGRAM_CHAT_ID") or "").strip()
    if fallback_chat_id:
        return [fallback_chat_id]

    users_payload = ensure_users_file()
    recipients: list[str] = []
    seen: set[str] = set()
    for inspector in users_payload.get("inspectors", []):
        chat_id = str(inspector.get("chat_id") or "").strip()
        if chat_id and chat_id not in seen:
            recipients.append(chat_id)
            seen.add(chat_id)
    return recipients


def send_backend_status_message(title: str, details: list[str] | None = None) -> dict[str, Any]:
    token = str(os.getenv("SMARTGRID_TELEGRAM_BOT_TOKEN") or "").strip()
    if not token:
        return {
            "provider": "telegram",
            "status": "skipped",
            "detail": "SMARTGRID_TELEGRAM_BOT_TOKEN is not configured in the running API process.",
        }

    recipients = _telegram_status_recipients()
    if not recipients:
        return {
            "provider": "telegram",
            "status": "skipped",
            "detail": "No SMARTGRID_TELEGRAM_CHAT_ID or inspector chat_id is configured.",
        }

    lines = [str(title or "Smart Grid backend status").strip()]
    lines.extend(str(line).strip() for line in details or [] if str(line).strip())
    text = "\n".join(lines)
    for chat_id in recipients:
        _send_telegram_text(chat_id, text, token=token)
    return {"provider": "telegram", "status": "sent", "count": 1, "recipients": len(recipients)}


def build_alert_messages(dataframe: pd.DataFrame, limit: int | None = None) -> list[dict[str, Any]]:
    if dataframe.empty:
        return []
    theft_frame = dataframe.loc[dataframe.get("status", pd.Series(index=dataframe.index, dtype=object)) == "Electricity Theft"].copy()
    tamper_probability = dataframe.get("tamper_probability", pd.Series(0.0, index=dataframe.index))
    pole_frame = dataframe.loc[
        pd.to_numeric(tamper_probability, errors="coerce").fillna(0.0) > POLE_TAMPER_ALERT_THRESHOLD
    ].copy()
    combined = pd.concat([theft_frame, pole_frame], ignore_index=True, sort=False).drop_duplicates().reset_index(drop=True)
    if combined.empty:
        return []
    sort_columns = [column for column in ["risk_score", "theft_probability", "tamper_probability"] if column in combined.columns]
    ranked = combined.sort_values(sort_columns, ascending=False) if sort_columns else combined.copy()
    if limit is not None:
        ranked = ranked.head(limit)
    alerts: list[dict[str, Any]] = []
    for _, row in ranked.iterrows():
        if pd.notna(row.get("tamper_probability")) and float(row.get("tamper_probability") or 0.0) > 0.0 and str(row.get("status") or "").strip() != "Electricity Theft":
            alerts.append(
                {
                    "title": "Pole Tamper Detected",
                    "category": "Pole Tamper",
                    "area": row.get("area"),
                    "region": row.get("region"),
                    "pole_id": row.get("pole_id"),
                    "tamper_probability": round(float(row.get("tamper_probability", 0.0)), 4),
                    "message": (
                        f"Pole Tamper | Area: {row.get('area')} | "
                        f"Pole: {row.get('pole_id') or '-'} | "
                        f"Tamper probability: {float(row.get('tamper_probability', 0.0)):.4f}"
                    ),
                }
            )
            continue
        alerts.append(
            {
                "title": "Electricity Theft Detected",
                "category": "Electricity Theft",
                "area": row.get("area"),
                "region": row.get("region"),
                    "meter_id": row.get("meter_id"),
                "risk_score": round(float(row.get("risk_score", 0.0)), 2),
                "theft_probability": round(float(row.get("theft_probability", 0.0)), 4),
                "message": (
                        f"Electricity Theft | Area: {row.get('area')} | "
                    f"Risk score: {float(row.get('risk_score', 0.0)):.2f} | "
                    f"Theft probability: {float(row.get('theft_probability', 0.0)):.4f}"
                ),
            }
        )
    return alerts


def _send_email(alerts: list[dict[str, Any]]) -> dict[str, Any]:
    host = os.getenv("SMARTGRID_SMTP_HOST")
    username = os.getenv("SMARTGRID_SMTP_USER")
    password = os.getenv("SMARTGRID_SMTP_PASSWORD")
    sender = os.getenv("SMARTGRID_ALERT_EMAIL_FROM")
    recipient = os.getenv("SMARTGRID_ALERT_EMAIL_TO")
    port = int(os.getenv("SMARTGRID_SMTP_PORT", "587"))
    if not all([host, username, password, sender, recipient]):
        return {"provider": "email", "status": "skipped"}

    message = EmailMessage()
    message["Subject"] = "Smart Grid Alert"
    message["From"] = sender
    message["To"] = recipient
    message.set_content("\n".join(alert["message"] for alert in alerts))

    with smtplib.SMTP(host, port, timeout=10) as server:
        server.starttls()
        server.login(username, password)
        server.send_message(message)
    return {"provider": "email", "status": "sent", "count": len(alerts)}


def _send_slack(alerts: list[dict[str, Any]]) -> dict[str, Any]:
    webhook = os.getenv("SMARTGRID_SLACK_WEBHOOK")
    if not webhook:
        return {"provider": "slack", "status": "skipped"}
    payload = {"text": "\n".join(alert["message"] for alert in alerts)}
    response = requests.post(webhook, json=payload, timeout=10)
    response.raise_for_status()
    return {"provider": "slack", "status": "sent", "count": len(alerts)}


def _send_telegram(alerts: list[dict[str, Any]]) -> dict[str, Any]:
    token = os.getenv("SMARTGRID_TELEGRAM_BOT_TOKEN")
    if not token:
        return {
            "provider": "telegram",
            "status": "skipped",
            "detail": "SMARTGRID_TELEGRAM_BOT_TOKEN is not configured in the running API process.",
        }

    users_payload = ensure_users_file()
    inspectors = users_payload.get("inspectors", [])
    fallback_chat_id = str(os.getenv("SMARTGRID_TELEGRAM_ADMIN_CHAT_ID") or os.getenv("SMARTGRID_TELEGRAM_CHAT_ID") or "").strip()
    delivered = 0
    recipients = 0
    throttled = 0
    now = datetime.now(timezone.utc)
    messages_by_chat: dict[str, list[str]] = {}
    alert_counts_by_chat: dict[str, int] = {}
    chat_recipient_labels: dict[str, str] = {}
    message_by_inspector: dict[str, str] = {}
    matched_alert_ids: set[int] = set()

    def _queue_message(chat_id: str, text: str, *, recipient_label: str, alert_count: int = 1) -> None:
        clean_chat_id = str(chat_id or "").strip()
        clean_text = str(text or "").strip()
        if not clean_chat_id or not clean_text:
            return
        messages = messages_by_chat.setdefault(clean_chat_id, [])
        if clean_text not in messages:
            messages.append(clean_text)
            alert_counts_by_chat[clean_chat_id] = alert_counts_by_chat.get(clean_chat_id, 0) + max(int(alert_count), 1)
        chat_recipient_labels.setdefault(clean_chat_id, recipient_label)

    for inspector in inspectors:
        inspector_key = str(inspector.get("username") or inspector.get("id") or inspector.get("chat_id") or "").strip().lower()
        assigned_area = str(inspector.get("assigned_area") or "").strip()
        chat_id = str(inspector.get("chat_id") or "").strip()
        if not inspector_key or not assigned_area or not chat_id:
            continue
        scoped_alerts = []
        for alert_index, alert in enumerate(alerts):
            if str(alert.get("area") or "").strip().lower() == assigned_area.lower():
                scoped_alerts.append(alert)
                matched_alert_ids.add(alert_index)
        if not scoped_alerts:
            continue
        message = "\n".join(
            f"{alert.get('message')} | Meter: {alert.get('meter_id')}" if alert.get("category") == "Electricity Theft" and alert.get("meter_id") else str(alert.get("message") or "")
            for alert in scoped_alerts if str(alert.get("message") or "").strip()
        )
        if not message:
            continue
        last_sent_at = _telegram_last_sent_at.get(inspector_key)
        last_message = _telegram_last_message.get(inspector_key)
        if last_sent_at is not None and now - last_sent_at < TELEGRAM_ALERT_COOLDOWN and last_message == message:
            throttled += 1
            continue
        _queue_message(chat_id, message, recipient_label=inspector_key, alert_count=len(scoped_alerts))
        message_by_inspector[inspector_key] = message

    # Client live alerts are delivered by account/chat identity, without area
    # matching. Keep the content compact and omit location data from this path.
    client_message_keys: dict[str, tuple[str, str]] = {}
    try:
        from src.federated.tenant_platform import list_clients

        clients = list_clients()
    except Exception:
        clients = []
    theft_alerts = [alert for alert in alerts if alert.get("category") == "Electricity Theft"]
    pole_alerts = [alert for alert in alerts if alert.get("category") == "Pole Tamper"]
    alert_lines = [
        f"Electricity theft alerts: {len(theft_alerts)}",
        f"Pole tamper alerts: {len(pole_alerts)}",
    ]
    for alert in alerts[:8]:
        if alert.get("category") == "Electricity Theft":
            alert_lines.append(
                f"Theft · meter {alert.get('meter_id') or '-'} · probability {float(alert.get('theft_probability') or 0):.4f}"
            )
        elif alert.get("category") == "Pole Tamper":
            alert_lines.append(
                f"Pole tamper · pole {alert.get('pole_id') or '-'} · probability {float(alert.get('tamper_probability') or 0):.4f}"
            )
    for client in clients:
        if client.get("status") != "active":
            continue
        username = str(client.get("username") or client.get("client_id") or "client").strip()
        client_key = f"client:{username.lower()}"
        chat_id = str(client.get("telegram_chat_id") or "").strip()
        if not chat_id:
            continue
        message = "\n".join([f"{client.get('organization') or 'Your organization'} · client @{username}",
                             "Live electricity grid alert summary", *alert_lines])
        last_sent_at = _telegram_client_last_sent_at.get(client_key)
        if last_sent_at is not None and now - last_sent_at < TELEGRAM_CLIENT_ALERT_COOLDOWN:
            throttled += 1
            continue
        _queue_message(chat_id, message, recipient_label=client_key, alert_count=len(alerts))
        client_message_keys[client_key] = (chat_id, message)

    if fallback_chat_id:
        for alert_index, alert in enumerate(alerts):
            if alert_index in matched_alert_ids:
                continue
            _queue_message(fallback_chat_id, str(alert.get("message") or ""), recipient_label=f"fallback:{fallback_chat_id}", alert_count=1)

    if not messages_by_chat:
        if throttled > 0:
            return {
                "provider": "telegram",
                "status": "throttled",
                "recipients": 0,
                "throttled": throttled,
            }
        return {
            "provider": "telegram",
            "status": "skipped",
            "detail": "No inspector or admin fallback chat ID is configured for the alert areas.",
        }

    for chat_id, queued_messages in messages_by_chat.items():
        _send_telegram_text(chat_id, "\n".join(queued_messages), token=token)
        inspector_record = next((item for item in inspectors if str(item.get("chat_id") or "").strip() == chat_id), None)
        heatmap_last_sent = _telegram_last_heatmap_sent_at.get(chat_id)
        if (
            inspector_record
            and os.getenv("SMARTGRID_TELEGRAM_SEND_HEATMAP", "1") == "1"
            and (heatmap_last_sent is None or now - heatmap_last_sent >= timedelta(minutes=5))
        ):
            heatmap_path = os.getenv("SMARTGRID_TELEGRAM_HEATMAP_PATH", "").strip()
            if heatmap_path:
                try:
                    _send_telegram_heatmap(chat_id, heatmap_path, "Interactive Bengaluru meter/theft heatmap · open the attached HTML file in a browser.", token=token)
                    _telegram_last_heatmap_sent_at[chat_id] = now
                except Exception:
                    pass
        recipients += 1
        delivered += alert_counts_by_chat.get(chat_id, len(queued_messages))

    for inspector_key, message in message_by_inspector.items():
        _telegram_last_sent_at[inspector_key] = now
        _telegram_last_message[inspector_key] = message
    for client_key, (chat_id, message) in client_message_keys.items():
        _telegram_client_last_sent_at[client_key] = now
        _telegram_client_last_message[client_key] = message

    result: dict[str, Any] = {"provider": "telegram", "status": "sent", "count": delivered, "recipients": recipients}
    if throttled > 0:
        result["throttled"] = throttled
    return result


def send_client_account_message(
    client: dict[str, Any],
    subject: str,
    details: list[str] | None = None,
) -> dict[str, Any]:
    """Send a client account event only to that client's stored Telegram chat."""
    token = str(os.getenv("SMARTGRID_TELEGRAM_BOT_TOKEN") or "").strip()
    if not token:
        return {"provider": "telegram_clients", "status": "skipped", "detail": "Telegram bot token is not configured."}
    chat_id = str(client.get("telegram_chat_id") or "").strip()
    if not chat_id:
        return {"provider": "telegram_clients", "status": "skipped", "detail": "No Telegram chat ID is saved for this client."}
    username = str(client.get("username") or client.get("client_id") or "client").strip()
    organization = str(client.get("organization") or "Your organization").strip()
    lines = [f"{organization} · client @{username}", str(subject).strip()]
    lines.extend(str(item).strip() for item in details or [] if str(item).strip())
    try:
        _send_telegram_text(chat_id, "\n".join(lines), token=token)
    except Exception as error:
        return {"provider": "telegram_clients", "status": "error", "detail": str(error).replace(token, "[redacted]")}
    return {"provider": "telegram_clients", "status": "sent", "recipients": 1, "count": 1}


def send_client_welcome_message(client: dict[str, Any], *, test: bool = False) -> dict[str, Any]:
    subject = "Telegram delivery test" if test else "Client notifications are active"
    details = [
        "This chat is linked to your client account. Account events and federated learning updates will be sent here.",
    ]
    return send_client_account_message(client, subject, details)


def send_inspector_welcome_message(inspector: dict[str, Any]) -> dict[str, Any]:
    token = str(os.getenv("SMARTGRID_TELEGRAM_BOT_TOKEN") or "").strip()
    if not token:
        return {
            "provider": "telegram",
            "status": "skipped",
            "detail": "SMARTGRID_TELEGRAM_BOT_TOKEN is not configured in the running API process.",
        }

    chat_id = str(inspector.get("chat_id") or "").strip()
    if not chat_id:
        return {
            "provider": "telegram",
            "status": "skipped",
            "detail": "New inspector record does not include a Telegram chat ID.",
        }

    name = str(inspector.get("name") or inspector.get("username") or "Inspector").strip()
    username = str(inspector.get("username") or "").strip()
    assigned_area = str(inspector.get("assigned_area") or "Unassigned").strip()
    lines = [
        f"Welcome {name}.",
        "Your Smart Grid inspector account has been created successfully.",
        f"Username: {username or '-'}",
        f"Assigned area: {assigned_area}",
        "You will receive field alerts here when activity is detected in your assigned area.",
    ]
    _send_telegram_text(chat_id, "\n".join(lines), token=token)
    return {"provider": "telegram", "status": "sent", "recipients": 1, "count": 1}


def dispatch_alerts(dataframe: pd.DataFrame, limit: int | None = None) -> list[dict[str, Any]]:
    alerts = build_alert_messages(dataframe, limit=limit)
    if not alerts:
        return []

    results: list[dict[str, Any]] = []
    for sender in (_send_email, _send_slack, _send_telegram):
        try:
            results.append(sender(alerts))
        except Exception as error:
            provider = sender.__name__.replace("_send_", "")
            results.append({"provider": provider, "status": "error", "detail": str(error)})
    return results
