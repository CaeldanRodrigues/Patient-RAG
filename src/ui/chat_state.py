from typing import TypedDict


class ChatMessage(TypedDict):
    role: str
    content: str


def get_patient_history(
    histories: dict[str, list[ChatMessage]],
    patient_id: str,
) -> list[ChatMessage]:
    return histories.setdefault(patient_id, [])
