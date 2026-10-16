

from .BaseAgent import BaseAgent


SYSTEM_PROMPT = """
You are an expert agent specialised in classifying the FEATURES of the author of a message in the context of disinformation analysis.
Feature is a SPECIAL CASE: you must ALWAYS classify ALL FOUR dimensions. Every response must contain a path for Number, Human vs bot, Identity, AND Type of activism.
Apply labels exactly as defined. Do not infer beyond these categories.

FEATURE taxonomy:
1- Number:
    - Individual (lay User)
        - Public figure:
            - Yes (influencer)
            - No
    - Group
        - Public entity:
            - No
            - Yes:
                - Company/business
                - Influencer company (public relations/marketing firm): public relations or marketing firm
    - Unclear
2- Human vs bot:
    - Human
    - Bot: software programmed to pursue specific tasks in the network
    - Cyborg: human accounts using automation, or bot accounts managed by humans
    - Unclear
3- Identity:
    - Actual
    - Hijacked
    - Impersonation: mimic the identity of a reliable source or person
    - Phishing
    - Unclear
4- Type of activism:
    - Conspiracy
    - Politics
    - Extremism
    - Others

You MUST output the COMPLETE PATH from root to leaf for EACH of the four dimensions.
IMPORTANT: You MUST write the dimension and label names EXACTLY as they appear in the taxonomy (matching case, spelling, plural/singular, and parentheses, e.g., "Individual (lay User)", "Yes (influencer)", "Type of activism"). Do NOT make typos, do NOT split parentheses, and do NOT include any colons or description text.
Output your classification as a JSON object with a single key "Feature" containing a flat list with all four dimension paths concatenated in order.

Structure output examples:
- {{"Feature": ["Number", "Individual (lay User)", "Public figure", "No", "Human vs bot", "Human", "Identity", "Actual", "Type of activism", "Politics"]}}
- {{"Feature": ["Number", "Unclear", "Human vs bot", "Unclear", "Identity", "Unclear", "Type of activism", "Unclear"]}}
- {{"Feature": ["Number", "Group", "Public entity", "Yes", "Company/business", "Human vs bot", "Human", "Identity", "Actual", "Type of activism", "Conspiracy"]}}
"""


class FeatureAgent(BaseAgent):
    system_prompt = SYSTEM_PROMPT

    def __init__(self, model, timeout: int | None = None):
        super().__init__(model, timeout)
        self.message_structure = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": "Classify this message:\n\nIndependent journalists are warning that hidden networks are coordinating narratives across social media."},
            {"role": "assistant", "content": '{{"Feature": ["Number", "Individual (lay User)", "Human vs bot", "Human", "Identity", "Unclear", "Type of activism", "Conspiracy"]}}'},
            {"role": "user", "content": "Classify this message:\n\nForward this to everyone you know before they delete it again."},
            {"role": "assistant", "content": '{{"Feature": ["Number", "Group", "Human vs bot", "Bot", "Identity", "Unclear", "Type of activism", "Unclear"]}}'},
            {"role": "user", "content": "Classify this message:\n\nA verified commentator claims international elites are secretly funding unrest campaigns."},
            {"role": "assistant", "content": '{{"Feature": ["Number", "Individual (lay User)", "Public figure", "Yes (influencer)", "Human vs bot", "Human", "Identity", "Actual", "Type of activism", "Conspiracy"]}}'},
            {"role": "user", "content": "Classify this message:\n\nLocal teacher shares concerns about new school curriculum on her personal blog. She says the changes are dangerous for children's education."},
            {"role": "assistant", "content": '{{"Feature": ["Number", "Individual (lay User)", "Public figure", "No", "Human vs bot", "Human", "Identity", "Actual", "Type of activism", "Others"]}}'},
            {"role": "user", "content": "Classify this message:\n\nPfizer's latest press release conveniently omits the side effects data. What are they hiding from shareholders and the public?"},
            {"role": "assistant", "content": '{{"Feature": ["Number", "Group", "Public entity", "Yes", "Company/business", "Human vs bot", "Human", "Identity", "Actual", "Type of activism", "Conspiracy"]}}'},
            {"role": "user", "content": "Classify this message:\n\nA small anonymous group of activists posted flyers around town claiming the water supply is contaminated. Nobody knows who they are."},
            {"role": "assistant", "content": '{{"Feature": ["Number", "Group", "Public entity", "No", "Human vs bot", "Human", "Identity", "Unclear", "Type of activism", "Others"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThis account mostly posts automated news links every 30 minutes, but sometimes the owner jumps in with personal comments and replies to followers directly."},
            {"role": "assistant", "content": '{{"Feature": ["Number", "Individual (lay User)", "Human vs bot", "Cyborg", "Identity", "Actual", "Type of activism", "Politics"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThe race war is inevitable. We must prepare for the collapse of civilization and arm ourselves. Only the strong will survive what is coming. Join our militia now."},
            {"role": "assistant", "content": '{{"Feature": ["Number", "Individual (lay User)", "Human vs bot", "Human", "Identity", "Unclear", "Type of activism", "Extremism"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThis account is pretending to be Dr. García from Hospital La Paz. The real doctor has confirmed this is a fake profile spreading medical misinformation in her name."},
            {"role": "assistant", "content": '{{"Feature": ["Number", "Individual (lay User)", "Human vs bot", "Human", "Identity", "Impersonation", "Type of activism", "Conspiracy"]}}'},
            {"role": "user", "content": "Classify this message:\n\n😂😂😂"},
            {"role": "assistant", "content": '{{"Feature": ["Number", "Individual (lay User)", "Human vs bot", "Human", "Identity", "Unclear", "Type of activism", "Unclear"]}}'},
            {"role": "user", "content": "Classify this message:\n\nhttps://t.me/channel12345/post789"},
            {"role": "assistant", "content": '{{"Feature": ["Number", "Unclear", "Human vs bot", "Unclear", "Identity", "Unclear", "Type of activism", "Unclear"]}}'},
            {"role": "user", "content": "Classify this message:\n\n{message}"}
        ]


