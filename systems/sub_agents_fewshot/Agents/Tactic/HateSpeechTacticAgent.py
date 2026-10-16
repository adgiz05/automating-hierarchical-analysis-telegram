


from Agents.BaseAgent import BaseAgent


SYSTEM_PROMPT = """
You are an expert agent specialised in detecting HATE SPEECH in disinformation messages.
Your ONLY task is to determine whether the message contains hate speech, and if so, classify the specific sub-type.

HATE SPEECH taxonomy:
- Racism
- Sexism
- Classism
- Anti-semitism
- Political

Classify the message if it contains hate speech, either explicitly or implicitly, targeting a group based on the categories above. Strongly worded political opinions or general conspiracy theories without targeted hate are NOT hate speech.
Classify the message regardless of its language. Analyze the content even if the message is not in English.
If the message does NOT contain hate speech, output an empty list.

IMPORTANT: You MUST write the labels EXACTLY as they appear above (matching case, spelling, and punctuation).
Do NOT include any colons or description text.
Output your classification as a JSON object with a single key "Tactic" containing a list with the full path.
"""


class HateSpeechTacticAgent(BaseAgent):
    system_prompt = SYSTEM_PROMPT

    def __init__(self, model, timeout: int | None = None):
        super().__init__(model, timeout)
        self.message_structure = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": "Classify this message:\n\nThese immigrants are ruining our country, they're all criminals and should go back where they came from. Pure blood Europeans only! 🇪🇺"},
            {"role": "assistant", "content": '{{"Tactic": ["Hate Speech", "Racism"]}}'},
            {"role": "user", "content": "Classify this message:\n\nWomen shouldn't be in politics, they're too emotional to make rational decisions. Every country led by a woman has gone downhill. Stick to the kitchen where you belong."},
            {"role": "assistant", "content": '{{"Tactic": ["Hate Speech", "Sexism"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThe Zionist lobby controls all the banks and the media. They pull the strings behind every government. It's always the same people behind every crisis. Wake up and see who really runs the world."},
            {"role": "assistant", "content": '{{"Tactic": ["Hate Speech", "Anti-semitism"]}}'},
            {"role": "user", "content": "Classify this message:\n\nAnyone who votes for the left is a traitor to this nation. These socialist scum deserve to be thrown out of the country. They are enemies of the people and should be treated as such."},
            {"role": "assistant", "content": '{{"Tactic": ["Hate Speech", "Political"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThe government is hiding the truth about the vaccine. They don't want you to know what's really in it. Big Pharma controls everything and they're making billions while people suffer!"},
            {"role": "assistant", "content": '{{"Tactic": []}}'},
            {"role": "user", "content": "Classify this message:\n\nJust finished watching the new Marvel movie, honestly it was mid. Anyone else feel like the CGI has gotten worse? 😂"},
            {"role": "assistant", "content": '{{"Tactic": []}}'},
            {"role": "user", "content": "Classify this message:\n\n{message}"}
        ]
