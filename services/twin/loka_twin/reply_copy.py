"""Language for the twin's new turns and the fixed replies used when a model is unavailable."""

from typing import Literal

from .text import t

Language = Literal["zh", "en"]

ENGLISH = {
    "acknowledgement": "Got it. What would you like to talk about next?",
    "small_talk": "Take care. I'll be here when you want to talk again.",
    "who_are_you": "I'm your AI twin. I can learn from what you share and help you think through choices.",
    "asked_us": "Tell me what you're working on or share something you want me to read.",
    "about_the_chat": "I can talk with you about what you've shared. What would you like to revisit?",
    "generic": "I heard you. What would you like me to focus on?",
    "upload": "Choose a file or folder to upload from Permissions in the preview desk.",
    "material.queued": "I've got “{name}”. I'll read it and come back to you.",
    "material.done": "I finished reading “{name}” and saved {count} things I learned.",
    "material.done_nothing": "I finished reading “{name}”. I didn't find anything new to keep.",
    "material.failed_note": "I couldn't read “{name}”. Try sending the material again.",
    "research.choosing": "Choosing a topic",
    "research.queued": "I'll look up “{topic}” and let you know what I find.",
    "research.queued_auto": "I'll pick something to look up and let you know what I find.",
    "research.found_nothing": "No reliable sources found",
    "research.failed_note": "I couldn't find reliable sources for “{topic}”. Want to try a different search?",
    "research.done_note": "I finished looking up “{topic}” and saved {count} findings in the preview desk.",
    "research.done_note_auto": "I looked up “{topic}” and saved {count} findings in the preview desk.",
    "material_question": "What could you show me so I can understand your work better?",
    "material_why": "A recent example would help me see what matters to you.",
    "material_point_repo": "Share a file or folder",
    "material_tell_me": "I'll tell you",
    "material_not_now": "Not now",
}

FIXED_ZH_KEYS = {
    "acknowledgement": "nothing_to_judge.reply",
    "small_talk": "small_talk.reply",
    "who_are_you": "who_are_you.reply",
    "asked_us": "asked_us.reply",
    "about_the_chat": "about_the_chat.reply",
    "generic": "nothing_to_judge.reply",
}

def copy(language: Language | None, key: str, **values: object) -> str:
    if language == "en":
        return ENGLISH[key].format(**values)
    if key == "upload":
        return t("material.upload_required")
    return t(FIXED_ZH_KEYS.get(key, key), **values)


def system_language(system: str, language: Language | None) -> str:
    if language == "zh":
        return system + "\n" + t("voice.reply_in_chinese")
    if language == "en":
        return system + "\nWrite the entire reply in English. Preserve names, code, and direct quotations."
    return system
