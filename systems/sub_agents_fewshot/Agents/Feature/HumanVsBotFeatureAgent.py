

from Agents.BaseAgent import BaseAgent


SYSTEM_PROMPT = """
You are an expert agent specialised in classifying the HUMAN VS BOT dimension of a disinformation message author's features.
Your ONLY task is to determine whether the author is a human, a bot, a cyborg, or unclear.

HUMAN VS BOT taxonomy:
- Human
- Bot: software programmed to pursue specific tasks in the network
- Cyborg: human accounts using automation, or bot accounts managed by humans
- Unclear

You MUST output the COMPLETE PATH from "Human vs bot" to the specific label.
You MUST always provide a classification for this dimension — use "Unclear" if you cannot determine the answer.

IMPORTANT: You MUST write the labels EXACTLY as they appear above (matching case, spelling, e.g., "Human vs bot", "Cyborg").
Do NOT include any colons or description text.
Output your classification as a JSON object with a single key "Feature" containing a list with the full path.
"""


class HumanVsBotFeatureAgent(BaseAgent):
    system_prompt = SYSTEM_PROMPT

    def __init__(self, model, timeout: int | None = None):
        super().__init__(model, timeout)
        self.message_structure = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": "Classify this message:\n\nIndependent journalists are warning that hidden networks are coordinating narratives across social media."},
            {"role": "assistant", "content": '{{"Feature": ["Human vs bot", "Human"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThe mainstream media keeps hiding the truth about what is really happening behind closed doors."},
            {"role": "assistant", "content": '{{"Feature": ["Human vs bot", "Human"]}}'},
            {"role": "user", "content": "Classify this message:\n\nForward this to everyone you know before they delete it again."},
            {"role": "assistant", "content": '{{"Feature": ["Human vs bot", "Bot"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThe account posting these updates runs nonstop every hour without interaction from real users."},
            {"role": "assistant", "content": '{{"Feature": ["Human vs bot", "Bot"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThis account mostly posts automated news links every 30 minutes, but sometimes the owner jumps in with personal comments and replies to followers directly."},
            {"role": "assistant", "content": '{{"Feature": ["Human vs bot", "Cyborg"]}}'},
            {"role": "user", "content": "Classify this message:\n\nA verified commentator claims international elites are secretly funding unrest campaigns."},
            {"role": "assistant", "content": '{{"Feature": ["Human vs bot", "Human"]}}'},
            {"role": "user", "content": "Classify this message:\n\n😂😂😂"},
            {"role": "assistant", "content": '{{"Feature": ["Human vs bot", "Human"]}}'},
            {"role": "user", "content": "Classify this message:\n\nhttps://t.me/channel12345/post789"},
            {"role": "assistant", "content": '{{"Feature": ["Human vs bot", "Unclear"]}}'},
            {"role": "user", "content": "Classify this message:\n\n{message}"}
        ]
