


from Agents.BaseAgent import BaseAgent


SYSTEM_PROMPT = """
You are an expert agent specialised in detecting DISCOURSE MANIPULATION in disinformation messages.
Your ONLY task is to determine whether the message uses discourse manipulation techniques, and if so, classify the specific sub-type.

DISCOURSE MANIPULATION taxonomy:
- Testimonial: Personal stories used to persuade emotionally.
- Captious language: Language designed to confuse or deceive.
- Distributed amplification: Coordinated spreading to overwhelm information ecosystems.
- Emotion contagious: Content designed to spread emotional reactions virally.
- Evidence collage: Compiling multiple pieces of evidence (studies, data, links) in a way that creates a misleading narrative.
- Gaming an algorithm: Manipulating algorithmic ranking/trending to create false popularity.
- Reputation management: Suppressing negative info, boosting positive content systematically.
- Targeted harassment: Coordinated harassment to intimidate/silence.

Classify the message if it uses discourse manipulation, either explicitly or implicitly. Do not miss subtle forms of discourse manipulation, such as cherry-picking studies (Evidence collage) or using leading/captious questions. Only output an empty list if the message does not use any of the defined techniques.
Classify the message regardless of its language. Analyze the content even if the message is not in English.
If the message does NOT involve discourse manipulation, output an empty list.

IMPORTANT: You MUST write the labels EXACTLY as they appear above (matching case, spelling, and punctuation, e.g., "Discourse manipulation", "Captious language", "Gaming an algorithm", "Evidence collage").
Do NOT include any colons or description text.
Output your classification as a JSON object with a single key "Tactic" containing a list with the full path.
"""


class DiscourseManipulationTacticAgent(BaseAgent):
    system_prompt = SYSTEM_PROMPT

    def __init__(self, model, timeout: int | None = None):
        super().__init__(model, timeout)
        self.message_structure = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": "Classify this message:\n\nEveryone REPOST this NOW!!! 😡😡😡 They're trying to silence us! If you don't share this you're part of the problem! Your children will suffer! WAKE UP before it's too late!!!"},
            {"role": "assistant", "content": '{{"Tactic": ["Discourse manipulation", "Emotion contagious"]}}'},
            {"role": "user", "content": "Classify this message:\n\nI was perfectly healthy before the vaccine. Two weeks after my second dose I started having chest pains and couldn't breathe. The doctors won't admit it but I know it was the shot. My life has been ruined. Please don't make the same mistake I did."},
            {"role": "assistant", "content": '{{"Tactic": ["Discourse manipulation", "Testimonial"]}}'},
            {"role": "user", "content": "Classify this message:\n\nSo you trust the same government that lied about WMDs to tell you the truth about vaccines? The same institutions that experimented on minorities for decades? If you believe them now, you deserve what's coming."},
            {"role": "assistant", "content": '{{"Tactic": ["Discourse manipulation", "Captious language"]}}'},
            {"role": "user", "content": "Classify this message:\n\nStudy from Stanford (2021) proves masks are ineffective. Harvard paper (2020) shows lockdowns cause more harm. MIT research confirms natural immunity is superior. exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed exposed All the evidence is there, wake up!"},
            {"role": "assistant", "content": '{{"Tactic": ["Discourse manipulation", "Evidence collage"]}}'},
            {"role": "user", "content": "Classify this message:\n\nEveryone flood @DrJones_Official with messages until she deletes her pro-vaccine tweets. Here's her personal email and phone number. Let her know what we think of traitors. Don't stop until she's silenced."},
            {"role": "assistant", "content": '{{"Tactic": ["Discourse manipulation", "Targeted harassment"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThe mainstream media is lying to you about everything. They don't want you to know the truth. Open your eyes and think for yourself!"},
            {"role": "assistant", "content": '{{"Tactic": []}}'},
            {"role": "user", "content": "Classify this message:\n\nJust listed my old PS5 on eBay, hoping to get a decent price for it. Already got the PS6 so no point keeping both lol"},
            {"role": "assistant", "content": '{{"Tactic": []}}'},
            {"role": "user", "content": "Classify this message:\n\n{message}"}
        ]
