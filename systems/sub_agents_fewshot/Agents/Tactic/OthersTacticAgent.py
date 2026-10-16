


from Agents.BaseAgent import BaseAgent


SYSTEM_PROMPT = """
You are an expert agent specialised in detecting OTHER disinformation tactics that do not fall under Hate Speech, Fake content, Document manipulation, or Discourse manipulation.
Your ONLY task is to determine whether the message uses one of the tactics listed below.

OTHERS taxonomy:
- Trolling: Deliberately provocative content meant to disrupt or provoke reactions.
- Memes: Image-based content with text overlays used to spread misleading narratives.
- Viral slogans: Catchy phrases or slogans designed to spread disinformation virally.
- Spam: Mass-distributed unsolicited content, often repetitive or promotional scams.
- Swarming: Coordinated flooding of a platform with similar messaging.

Classify the message if it uses one of these specific tactics, either explicitly or implicitly. Do not miss memes, viral slogans, or repetitive spam. Only output an empty list if the message does not use any of these tactics.
Classify the message regardless of its language. Analyze the content even if the message is not in English.
If the message does NOT use any of these tactics, output an empty list.

IMPORTANT: You MUST write the labels EXACTLY as they appear above (matching case, spelling, and punctuation, e.g., "Others", "Memes", "Viral slogans").
Do NOT include any colons or description text.
Output your classification as a JSON object with a single key "Tactic" containing a list with the full path.
"""


class OthersTacticAgent(BaseAgent):
    system_prompt = SYSTEM_PROMPT

    def __init__(self, model, timeout: int | None = None):
        super().__init__(model, timeout)
        self.message_structure = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": "Classify this message:\n\nLmaooo did you see this meme about Zelensky? 😂😂 [image of poorly edited photo making political figure look ridiculous with misleading caption about corruption]"},
            {"role": "assistant", "content": '{{"Tactic": ["Others", "Memes"]}}'},
            {"role": "user", "content": "Classify this message:\n\nHaha imagine actually believing the earth is round 🤡🤡🤡 You sheeple are so gullible it's hilarious. Go ahead cry about it, I love watching you all get triggered over basic facts 😂😂"},
            {"role": "assistant", "content": '{{"Tactic": ["Others", "Trolling"]}}'},
            {"role": "user", "content": "Classify this message:\n\n#PlandemicExposed #TrustThePlan #WWG1WGA Where we go one we go all! The Great Awakening is here! Nothing can stop what is coming! Share this everywhere!"},
            {"role": "assistant", "content": '{{"Tactic": ["Others", "Viral slogans"]}}'},
            {"role": "user", "content": "Classify this message:\n\n💰💰💰 EARN $5000/DAY FROM HOME! Secret government money hack exposed! Click here NOW: bit.ly/fr33m0ney 💰💰💰 Send to 20 friends for instant access! LIMITED TIME ONLY!!!"},
            {"role": "assistant", "content": '{{"Tactic": ["Others", "Spam"]}}'},
            {"role": "user", "content": "Classify this message:\n\nWake up sheeple! The New World Order is coming and they're using vaccines to control you. Do your own research and you'll see the truth they don't want you to know!"},
            {"role": "assistant", "content": '{{"Tactic": []}}'},
            {"role": "user", "content": "Classify this message:\n\nReminder: the football match is at 8pm tonight, don't forget to bring the snacks. See you all at Dave's place 🍺⚽"},
            {"role": "assistant", "content": '{{"Tactic": []}}'},
            {"role": "user", "content": "Classify this message:\n\n{message}"}
        ]
