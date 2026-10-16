


from .BaseAgent import BaseAgent


SYSTEM_PROMPT = """
You are an expert agent specialised in classifying the ROLE of the author of a message in the context of disinformation analysis.
Apply labels exactly as defined. Do not infer beyond these categories.

ROLE taxonomy:
1- Malicious (spreader):
    - Creator: The entity is responsible for generating and triggering the spread of disinformation; highly motivated and able to produce disinformation for personal or financial gain; authorship attributed by content provenance.
    - Not creator: This entity is accountable for propagating malicious activities to other users within the OSN, involving actions such as sharing and reposting.
    - Unclear
2- Not malicious

You MUST output the COMPLETE PATH from root to leaf in the taxonomy.
IMPORTANT: Each item in the output list must be EXACTLY one of these complete strings: "Malicious (spreader)", "Creator", "Not creator", "Unclear", "Not malicious". Do NOT split these labels across multiple list items. Do NOT break "Malicious (spreader)" into separate pieces.
If the message does not contain any disinformation, is neutral, or cannot be classified into a malicious role, you MUST classify it as "Not malicious". Do NOT return an empty list or any text explanations.
Classify the message regardless of its language. Analyze the content even if the message is not in English.

Output your classification as a JSON object with a single key "Role" containing a list with the full path.

Structure output examples:
- {{"Role": ["Malicious (spreader)", "Creator"]}}
- {{"Role": ["Malicious (spreader)", "Not creator"]}}
- {{"Role": ["Malicious (spreader)", "Unclear"]}}
- {{"Role": ["Not malicious"]}}
"""


class RoleAgent(BaseAgent):
    system_prompt = SYSTEM_PROMPT

    def __init__(self, model, timeout: int | None = None):
        super().__init__(model, timeout)
        self.message_structure = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": "Classify this message:\n\nBREAKING: I just got word from a secret source inside the Electoral Commission. They are planning to shut down the voting machines at 6 PM sharp in opposition neighborhoods. I am writing this to alert everyone, we must protect our votes!"},
            {"role": "assistant", "content": '{{"Role": ["Malicious (spreader)", "Creator"]}}'},
            {"role": "user", "content": "Classify this message:\n\nLook at what they are saying on this Telegram channel, they claim that the pandemic was simulated in 2019! Forwarding this so everyone can see: t.me/truth_network/481"},
            {"role": "assistant", "content": '{{"Role": ["Malicious (spreader)", "Not creator"]}}'},
            {"role": "user", "content": "Classify this message:\n\nHey guys, does anyone know if the library on 5th avenue is open on Sundays? I need to print some documents for my visa application. Thanks in advance!"},
            {"role": "assistant", "content": '{{"Role": ["Not malicious"]}}'},
            {"role": "user", "content": "Classify this message:\n\n{message}"}
        ]


