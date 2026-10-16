


from Agents.BaseAgent import BaseAgent


SYSTEM_PROMPT = """
You are an expert agent specialised in detecting DOCUMENT MANIPULATION in disinformation messages.
Your ONLY task is to determine whether the message involves document manipulation, and if so, classify the specific sub-type.

DOCUMENT MANIPULATION taxonomy:
- Misinfographic: Infographics with fabricated or misleading statistics/data, often using fake logos or institutions.
- Recontextualized media: Real media (photos, videos, documents) presented in a false context to mislead.
- Typesquatting: Using domain names that deliberately MIMIC legitimate sources by altering spelling (e.g., "g00gle.com", "amaz0n.net", "wh0.org"). Simply sharing a link to ANY website is NOT Typesquatting — the domain itself must be a deceptive imitation of a real, well-known domain.

Classify the message if it involves document manipulation, either explicitly or implicitly, such as presenting real media in a false context (Recontextualized media) or creating fabricated infographics (Misinfographic).
Sharing links to websites, referencing studies, or making unverified claims is NOT document manipulation.
Classify the message regardless of its language. Analyze the content even if the message is not in English.
If the message does NOT involve document manipulation, output an empty list.

IMPORTANT: You MUST write the labels EXACTLY as they appear above (matching case, spelling, and punctuation).
Do NOT include any colons or description text.
Output your classification as a JSON object with a single key "Tactic" containing a list with the full path.
"""


class DocumentManipulationTacticAgent(BaseAgent):
    system_prompt = SYSTEM_PROMPT

    def __init__(self, model, timeout: int | None = None):
        super().__init__(model, timeout)
        self.message_structure = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": "Classify this message:\n\nLook at this infographic showing that vaccines cause autism in 87% of children! The numbers don't lie people! [image attached with fabricated statistics and fake CDC logo]"},
            {"role": "assistant", "content": '{{"Tactic": ["Document manipulation", "Misinfographic"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThis photo from Syria shows children injured by NATO bombing! Spread the truth! [photo is actually from a 2015 earthquake in Nepal, taken completely out of context]"},
            {"role": "assistant", "content": '{{"Tactic": ["Document manipulation", "Recontextualized media"]}}'},
            {"role": "user", "content": "Classify this message:\n\nRead the REAL report the WHO doesn't want you to see: https://www.wh0-health.org/covid-truth-report.pdf They are hiding the data from the public!"},
            {"role": "assistant", "content": '{{"Tactic": ["Document manipulation", "Typesquatting"]}}'},
            {"role": "user", "content": "Classify this message:\n\nWatch this video from 2019 showing military trucks in Wuhan! They were already preparing for the pandemic! https://t.me/truthchannel/1234"},
            {"role": "assistant", "content": '{{"Tactic": []}}'},
            {"role": "user", "content": "Classify this message:\n\nNew study proves masks are harmful: https://euskalnews.tv/video/dr-malone-interview Check this out and share!"},
            {"role": "assistant", "content": '{{"Tactic": []}}'},
            {"role": "user", "content": "Classify this message:\n\n{message}"}
        ]
