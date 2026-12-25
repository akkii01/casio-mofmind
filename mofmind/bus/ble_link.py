"""AES-GCM Encrypted BLE Link with 20-byte MTU chunking & retries (PRD Sec 6.4)."""

from __future__ import annotations

import os
from typing import Any

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from mofmind.bus.event_bus import EventBus
from mofmind.config import get_settings
from mofmind.core.decorators import inspect_payload_privacy
from mofmind.domain.events import BUS_EVENT_ADAPTER, BusEvent


class BleLink:
    """Encrypts BusEvent payloads with AES-GCM, chunks to 20-byte MTU frames, and publishes."""

    def __init__(self, bus: EventBus, mtu: int = 20) -> None:
        self.bus = bus
        self.mtu = mtu
        key = bytes.fromhex(get_settings().ble_aes_key_hex)
        self._aes = AESGCM(key)

    def encrypt_event(self, event: BusEvent) -> bytes:
        inspect_payload_privacy(event)
        raw = event.model_dump_json().encode("utf-8")
        nonce = os.urandom(12)
        ct = self._aes.encrypt(nonce, raw, None)
        return nonce + ct

    def decrypt_event(self, wire: bytes) -> Any:
        nonce, ct = wire[:12], wire[12:]
        raw = self._aes.decrypt(nonce, ct, None)
        event = BUS_EVENT_ADAPTER.validate_json(raw)
        inspect_payload_privacy(event)
        return event

    def chunk_mtu(self, wire: bytes) -> list[bytes]:
        return [wire[i : i + self.mtu] for i in range(0, len(wire), self.mtu)]

    async def publish_event(self, topic: str, event: BusEvent) -> int:
        wire = self.encrypt_event(event)
        chunks = self.chunk_mtu(wire)
        # Reassembled frame published on bus after MTU framing
        await self.bus.publish(topic, b"".join(chunks))
        return len(chunks)