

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
            {"role": "user", "content": "Classify this message:\n\nFauci is a criminal who funded gain-of-function research that created COVID. He should be arrested and tried for crimes against humanity! Lock him up!"},
            {"role": "assistant", "content": '{{"Target": ["Individual", "Scientific/medical"]}}'},
            {"role": "user", "content": "Classify this message:\n\nGreta Thunberg is a puppet controlled by globalist elites. She knows nothing about climate science and is being used to push a radical agenda. Someone needs to stop her."},
            {"role": "assistant", "content": '{{"Target": ["Individual", "Activist"]}}'},
            {"role": "user", "content": "Classify this message:\n\nPresident Sánchez is a traitor who sold out the country to the separatists. He should be removed from office and put on trial for treason."},
            {"role": "assistant", "content": '{{"Target": ["Individual", "Political"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThat specific journalist from CNN is a total fraud, he's been caught making up stories three times now. Someone needs to expose him personally"},
            {"role": "assistant", "content": '{{"Target": ["Individual", "Others"]}}'},
            {"role": "user", "content": "Classify this message:\n\nDoctors and scientists are ALL bought by Big Pharma! Don't trust anything the WHO says, they've been lying to us for years about ivermectin. The whole medical establishment is corrupt 💊🤮"},
            {"role": "assistant", "content": '{{"Target": ["Group", "Scientific/medical"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThose climate activists from Extinction Rebellion are nothing but terrorists! They block roads, destroy property, and ruin ordinary people's lives. They should all be locked up."},
            {"role": "assistant", "content": '{{"Target": ["Group", "Activist"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThe socialist party is destroying this country from within. Every single one of their politicians is corrupt and they are stealing taxpayer money. Vote them ALL out!"},
            {"role": "assistant", "content": '{{"Target": ["Group", "Political"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThese refugees are all criminals bringing crime and disease to our communities. They don't belong here and they're taking jobs from real citizens."},
            {"role": "assistant", "content": '{{"Target": ["Group", "Minorities"]}}'},
            {"role": "user", "content": "Classify this message:\n\nWake up people! The truth is being hidden from us. They don't want you to know what's really going on. Do your own research and open your eyes!"},
            {"role": "assistant", "content": '{{"Target": ["Undetermined"]}}'},
            {"role": "user", "content": "Classify this message:\n\nAll mainstream media outlets are controlled by the globalist elites. Every single news channel pushes the same propaganda narrative"},
            {"role": "assistant", "content": '{{"Target": ["Undetermined"]}}'},
            {"role": "user", "content": "Classify this message:\n\n{message}"}
        ]


