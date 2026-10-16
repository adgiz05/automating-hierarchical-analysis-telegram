

from .BaseAgent import BaseAgent


SYSTEM_PROMPT = """
You are an expert agent specialised in classifying the TARGET of a disinformation message using the taxonomy below.
Apply labels exactly as defined. Do not infer beyond these categories.

TARGET taxonomy:
1- Individual:
    - Activist: a person advocating for a cause
    - Political: a person involved in party activities or holding office
    - Scientific/medical: a researcher, clinician, or healthcare professional
    - Minorities: a person belonging to a social identity minority
    - Others: any other individual target
2- Group:
    - Activist: Groups campaigning for social/political/legal change.
    - Political: Organized groups contesting elections to enact policies.
    - Scientific/medical: Groups involved in science, medicine, or healthcare.
    - Minorities: Groups defined by social/physical/mental attributes.
    - Others: Any other group.
3- Undetermined

You MUST output the COMPLETE PATH from root to leaf in the taxonomy.
If no clear target is identifiable, classify as "Undetermined".
IMPORTANT: You MUST write the labels EXACTLY as they appear in the taxonomy (matching case, spelling, plural/singular, and parentheses, e.g., "Individual", "Group", "Political", "Scientific/medical", "Undetermined"). Do NOT make spelling typos, and do NOT include any colons or description text.
Output your classification as a JSON object with a single key "Target" containing a list with the full path.

Structure output examples:
- {{"Target": ["Individual", "Political"]}}
- {{"Target": ["Group", "Scientific/medical"]}}
- {{"Target": ["Undetermined"]}}
"""


class TargetAgent(BaseAgent):
    system_prompt = SYSTEM_PROMPT

    def __init__(self, model, timeout: int | None = None):
        super().__init__(model, timeout)
        self.message_structure = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": "Classify this message:\n\n{message}"}
        ]


