

from Agents.BaseAgent import BaseAgent


SYSTEM_PROMPT = """
You are an expert agent specialised in classifying the NUMBER dimension of a disinformation message author's features.
Your ONLY task is to determine whether the author is an individual, a group, or unclear, and to classify further down the hierarchy.

NUMBER taxonomy:
- Individual (lay User):
    - Public figure:
        - Yes (influencer)
        - No
- Group:
    - Public entity:
        - No
        - Yes:
            - Company/business
            - Influencer company (public relations/marketing firm)
- Unclear

You MUST output the COMPLETE PATH from "Number" to the most specific applicable label.
You MUST always provide a classification for this dimension — use "Unclear" if you cannot determine the answer.

IMPORTANT: You MUST write the labels EXACTLY as they appear above (matching case, spelling, plural/singular, and parentheses, e.g., "Individual (lay User)", "Yes (influencer)", "Influencer company (public relations/marketing firm)").
Do NOT split compound labels. Do NOT include any colons or description text.
Output your classification as a JSON object with a single key "Feature" containing a list with the full path.
"""


class NumberFeatureAgent(BaseAgent):
    system_prompt = SYSTEM_PROMPT

    def __init__(self, model, timeout: int | None = None):
        super().__init__(model, timeout)
        self.message_structure = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": "Classify this message:\n\nIndependent journalists are warning that hidden networks are coordinating narratives across social media."},
            {"role": "assistant", "content": '{{"Feature": ["Number", "Individual (lay User)"]}}'},
            {"role": "user", "content": "Classify this message:\n\nForward this to everyone you know before they delete it again."},
            {"role": "assistant", "content": '{{"Feature": ["Number", "Group"]}}'},
            {"role": "user", "content": "Classify this message:\n\nA verified commentator claims international elites are secretly funding unrest campaigns."},
            {"role": "assistant", "content": '{{"Feature": ["Number", "Individual (lay User)", "Public figure", "Yes (influencer)"]}}'},
            {"role": "user", "content": "Classify this message:\n\nLocal teacher shares concerns about new school curriculum on her personal blog. She says the changes are dangerous for children's education."},
            {"role": "assistant", "content": '{{"Feature": ["Number", "Individual (lay User)", "Public figure", "No"]}}'},
            {"role": "user", "content": "Classify this message:\n\nResearchers connected to the campaign released another report questioning vaccine safety data."},
            {"role": "assistant", "content": '{{"Feature": ["Number", "Group", "Public entity", "Yes"]}}'},
            {"role": "user", "content": "Classify this message:\n\nPfizer's latest press release conveniently omits the side effects data. What are they hiding from shareholders and the public?"},
            {"role": "assistant", "content": '{{"Feature": ["Number", "Group", "Public entity", "Yes", "Company/business"]}}'},
            {"role": "user", "content": "Classify this message:\n\nA small anonymous group of activists posted flyers around town claiming the water supply is contaminated. Nobody knows who they are."},
            {"role": "assistant", "content": '{{"Feature": ["Number", "Group", "Public entity", "No"]}}'},
            {"role": "user", "content": "Classify this message:\n\n😂😂😂"},
            {"role": "assistant", "content": '{{"Feature": ["Number", "Individual (lay User)"]}}'},
            {"role": "user", "content": "Classify this message:\n\nhttps://t.me/channel12345/post789"},
            {"role": "assistant", "content": '{{"Feature": ["Number", "Unclear"]}}'},
            {"role": "user", "content": "Classify this message:\n\n{message}"}
        ]
