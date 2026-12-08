"""Read only task-user-visible records from the reconstructed AppWorld databases."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable
from typing import Any


MAX_ROWS = 500
MAX_VIEW_BYTES = 48 * 1024


def view(db: sqlite3.Connection, query: str, *args: Any, max_bytes: int | None = None) -> dict[str, Any]:
    """Bound each named result and say when some matching records were omitted."""
    limit = MAX_VIEW_BYTES if max_bytes is None else max_bytes
    rows = []
    used = 0
    for row in db.execute(query, args):
        record = dict(row)
        size = len(json.dumps(record, ensure_ascii=False).encode())
        if len(rows) == MAX_ROWS or used + size > limit:
            return {"rows": rows, "truncated": True}
        rows.append(record)
        used += size
    return {"rows": rows, "truncated": False}


def account_id(db: sqlite3.Connection, field: str, value: str) -> int:
    # The column is chosen by the supported app, never from dataset input.
    query = (
        "SELECT id FROM users WHERE phone_number = ?"
        if field == "phone_number"
        else "SELECT id FROM users WHERE email = ?"
    )
    row = db.execute(query, (value,)).fetchone()
    if row is None:
        raise ValueError("The task user has no account in the reconstructed app")
    return int(row["id"])


def spotify(db: sqlite3.Connection, owner: int, apis: set[str], spec: dict[str, Any]) -> dict[str, Any]:
    result = {
        "artists": view(
            db,
            """SELECT a.id, a.name, a.genre,
                (SELECT COUNT(*) FROM user_artist_followings f WHERE f.artist_id = a.id) AS follower_count
            FROM artists a ORDER BY a.id""",
        ),
        "albums": view(
            db,
            """SELECT id, title, genre, artist_ids, release_date, like_count, rating
            FROM albums ORDER BY id""",
        ),
        "playlists": view(db, "SELECT id, title, is_public FROM playlists WHERE user_id = ? ORDER BY id", owner),
        "playlist_song_membership": view(
            db,
            """SELECT m.playlist_id, s.id AS song_id, s.title, s.album_id, s.artist_ids, s.genre,
                s.release_date, s.duration, s.like_count, s.play_count
            FROM playlist_songs m JOIN songs s ON s.id = m.song_id JOIN playlists p ON p.id = m.playlist_id
            WHERE p.user_id = ? ORDER BY s.like_count DESC, m.playlist_id, s.id""",
            owner,
        ),
        "song_library": view(
            db,
            """SELECT s.id AS song_id, s.title, s.album_id, s.artist_ids, s.genre,
                s.release_date, s.duration, s.like_count, s.play_count
            FROM user_library_songs l JOIN songs s ON s.id = l.song_id
            WHERE l.user_id = ? ORDER BY s.id""",
            owner,
        ),
    }
    if apis & {"show_album_library", "show_album", "remove_album_from_library", "show_liked_albums", "search_albums"}:
        result["album_song_membership"] = view(
            db,
            """SELECT l.album_id, s.id AS song_id, s.title, s.artist_ids, s.genre,
                s.release_date, s.duration, s.like_count, s.play_count
            FROM user_library_albums l JOIN songs s ON s.album_id = l.album_id
            WHERE l.user_id = ? ORDER BY l.album_id, s.id""",
            owner,
        )
    if apis & {"show_liked_songs", "like_song", "review_song", "update_song_review", "show_song_reviews"}:
        result["liked_songs"] = view(
            db,
            """SELECT l.song_id, s.album_id, s.artist_ids, l.liked_at
            FROM song_likes l JOIN songs s ON s.id = l.song_id
            WHERE l.user_id = ? ORDER BY l.song_id""",
            owner,
        )
        result["song_reviews"] = view(
            db,
            """SELECT song_id, rating, title, text
            FROM song_reviews WHERE user_id = ? ORDER BY song_id""",
            owner,
        )
    if apis & {"show_liked_albums", "show_album_library"}:
        result["liked_albums"] = view(
            db,
            """SELECT l.album_id, a.title, a.artist_ids, l.liked_at
            FROM album_likes l JOIN albums a ON a.id = l.album_id
            WHERE l.user_id = ? ORDER BY l.album_id""",
            owner,
        )
    if apis & {"show_following_artists", "follow_artist", "unfollow_artist"}:
        result["following_artists"] = view(
            db,
            "SELECT artist_id FROM user_artist_followings WHERE user_id = ? ORDER BY artist_id",
            owner,
        )
    if apis & {"show_downloaded_songs", "download_song", "remove_song_from_library", "remove_album_from_library"}:
        result["downloaded_songs"] = view(
            db,
            "SELECT song_id, downloaded_at FROM user_downloaded_songs WHERE user_id = ? ORDER BY song_id",
            owner,
        )
    if "show_recommendations" in apis:
        result["recommendations"] = view(
            db,
            """SELECT r.song_id, s.title, s.album_id, s.artist_ids, s.genre,
                s.release_date, s.duration, s.like_count, s.play_count
            FROM recommendations r JOIN songs s ON s.id = r.song_id
            WHERE r.user_id = ? ORDER BY r.id""",
            owner,
        )
    if apis & {"show_current_song", "show_song_queue", "add_to_queue", "play_music", "next_song", "previous_song"}:
        result["music_player"] = view(
            db,
            """SELECT is_playing, is_looping, cursor_position, played_seconds, volume, queue_song_ids
            FROM music_players WHERE user_id = ?""",
            owner,
        )
    if apis & {
        "search_songs",
        "search_artists",
        "search_albums",
        "show_artist",
        "show_album",
        "show_song_queue",
        "add_to_queue",
        "show_current_song",
        "download_song",
    }:
        result["catalog_songs"] = view(
            db,
            """SELECT id AS song_id, title, album_id, artist_ids, genre, release_date, duration, play_count, like_count
            FROM songs ORDER BY id""",
            max_bytes=72 * 1024,
        )
    return result


def phone(db: sqlite3.Connection, owner: int, apis: set[str], spec: dict[str, Any]) -> dict[str, Any]:
    result = {
        "contacts": view(
            db,
            """SELECT c.id, c.first_name, c.last_name, c.phone_number, c.relationships, u.id AS phone_user_id
            FROM contacts c LEFT JOIN users u ON u.phone_number = c.phone_number
            WHERE c.user_id = ? ORDER BY c.id""",
            owner,
        ),
    }
    if apis & {"search_text_messages", "show_text_message", "send_text_message", "delete_text_message"}:
        result["texts"] = view(
            db,
            """SELECT g.id, g.sender_id, g.receiver_id, g.created_at, g.message
            FROM user_text_messages m JOIN global_text_messages g ON g.id = m.global_text_message_id
            WHERE m.user_id = ? ORDER BY g.created_at DESC, g.id""",
            owner,
        )
    if apis & {"search_voice_messages", "show_voice_message", "delete_voice_message"}:
        result["voice_messages"] = view(
            db,
            """SELECT g.id, g.sender_id, g.receiver_id, g.created_at, g.message
            FROM user_voice_messages m JOIN global_voice_messages g ON g.id = m.global_voice_message_id
            WHERE m.user_id = ? ORDER BY g.created_at DESC, g.id""",
            owner,
        )
    if apis & {"show_alarms", "update_alarm", "create_alarm", "delete_alarm"}:
        result["alarms"] = view(
            db,
            """SELECT id, time, label, enabled, repeat_days, snooze_minutes, vibration
            FROM alarms WHERE user_id = ? ORDER BY id""",
            owner,
        )
    return result


def venmo(db: sqlite3.Connection, owner: int, apis: set[str], spec: dict[str, Any]) -> dict[str, Any]:
    result = {"balance": view(db, "SELECT venmo_balance FROM users WHERE id = ?", owner)}
    if apis & {
        "show_transactions",
        "create_payment_request",
        "create_transaction",
        "create_transaction_comment",
        "like_transaction",
    }:
        result["own_transactions"] = view(
            db,
            """SELECT id, sender_id, receiver_id, created_at, amount, description, private, like_count
            FROM transactions WHERE sender_id = ?1 OR receiver_id = ?1 ORDER BY created_at DESC, id""",
            owner,
        )
    if apis & {
        "show_transactions",
        "create_payment_request",
        "show_received_payment_requests",
        "show_sent_payment_requests",
        "approve_payment_request",
        "deny_payment_request",
        "remind_payment_request",
    }:
        result["own_payment_requests"] = view(
            db,
            """SELECT id, sender_id, receiver_id, created_at, amount, description, approved_at, denied_at
            FROM payment_requests WHERE sender_id = ?1 OR receiver_id = ?1 ORDER BY created_at DESC, id""",
            owner,
        )
    if apis & {"show_social_feed", "like_transaction"}:
        # The feed includes public transactions involving friends, excluding the caller's own.
        day = spec["datetime"][:10] if re.search(r"\b(?:from|for) today\b", spec["instruction"], re.I) else None
        result["social_feed"] = view(
            db,
            """WITH friends AS (SELECT friend_id FROM friendships WHERE user_id = ?1)
            SELECT t.id, t.sender_id, t.receiver_id, t.created_at, t.amount, t.description, t.like_count,
                EXISTS (SELECT 1 FROM transaction_likes l WHERE l.transaction_id = t.id AND l.user_id = ?1)
                    AS already_liked
            FROM transactions t WHERE t.private = 0 AND (?2 IS NULL OR date(t.created_at) = ?2)
              AND ((t.sender_id IN friends AND t.receiver_id != ?1)
                OR (t.receiver_id IN friends AND t.sender_id != ?1))
            ORDER BY t.created_at DESC, t.id""",
            owner,
            day,
        )
        result["social_feed"]["date_scope"] = day
    return result


def simple_note(db: sqlite3.Connection, owner: int, apis: set[str], spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "notes": view(
            db,
            """SELECT id, title, content, tags, pinned, updated_at
            FROM notes WHERE user_id = ? ORDER BY updated_at DESC, id""",
            owner,
        ),
    }


def file_system(db: sqlite3.Connection, owner: int, apis: set[str], spec: dict[str, Any]) -> dict[str, Any]:
    matches = re.findall(r"""["'`](~/[^"'`\r\n]+)["'`]|(~/[^\s"'`<>]+)""", spec["instruction"])
    paths = sorted({(quoted or bare.rstrip(".,;:!?)]}")).rstrip("/") for quoted, bare in matches})
    if paths:
        # Match path boundaries so a scope such as ~/bills also excludes ~/bills-old.
        within = """user_id = ? AND EXISTS (
            SELECT 1 FROM json_each(?) requested
            WHERE rtrim(tilde_path, '/') = requested.value OR instr(tilde_path, requested.value || '/') = 1
        )"""
        args: tuple[Any, ...] = (owner, json.dumps(paths))
    else:
        within = "user_id = ?"
        args = (owner,)
    files = view(
        db,
        f"""SELECT tilde_path, created_at, updated_at, content,
            content GLOB 'binary:*...' AS content_is_binary_placeholder
        FROM files WHERE {within} ORDER BY tilde_path""",
        *args,
    )
    if any(record["content_is_binary_placeholder"] for record in files["rows"]):
        files["content_note"] = (
            "The content field is the exact text returned by AppWorld's file API. "
            "Rows marked content_is_binary_placeholder contain only the stored marker. "
            "The case files do not contain the original binary."
        )
    return {
        "path_scope": paths or ["~"],
        "directories": view(db, f"SELECT tilde_path FROM directories WHERE {within} ORDER BY tilde_path", *args),
        "files": files,
    }


def phone_venmo_links(
    phone_db: sqlite3.Connection, venmo_db: sqlite3.Connection, phone_owner: int
) -> list[dict[str, Any]]:
    # Link by email locally. The export only contains the matching AppWorld IDs.
    contacts = phone_db.execute(
        "SELECT id, email FROM contacts WHERE user_id = ? ORDER BY id LIMIT ?", (phone_owner, MAX_ROWS)
    )
    links = []
    for contact in contacts:
        if not contact["email"]:
            continue
        venmo_user = venmo_db.execute("SELECT id FROM users WHERE email = ?", (contact["email"],)).fetchone()
        if venmo_user is not None:
            links.append({"contact_id": contact["id"], "venmo_user_id": venmo_user["id"]})
    return links


PROJECTORS: dict[str, Callable[..., dict[str, Any]]] = {
    "file_system": file_system,
    "phone": phone,
    "simple_note": simple_note,
    "spotify": spotify,
    "venmo": venmo,
}
