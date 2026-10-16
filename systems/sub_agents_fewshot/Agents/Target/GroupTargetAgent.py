


from Agents.BaseAgent import BaseAgent


SYSTEM_PROMPT = """
You are an expert agent specialised in determining whether the TARGET of a disinformation message is a GROUP.
Your ONLY task is to decide if the message targets a group, and if so, classify the sub-type.

GROUP target taxonomy:
- Activist: Groups campaigning for social/political/legal change.
- Political: Organized groups contesting elections or enacting policies (e.g., parties, governments, parliaments).
- Scientific/medical: Groups involved in science, medicine, or healthcare (e.g., WHO, medical establishment, pharmaceutical industry).
- Minorities: Groups defined by social/physical/mental attributes.
- Others: Any other group.

Only classify a target if the message actively attacks, blames, delegitimizes, or harasses a SPECIFIC IDENTIFIABLE group. If the message only mentions a group as a victim of a tragedy, or discusses a topic (like vaccines or a virus) without explicitly targeting the institutions/scientists, you MUST NOT classify it as a target (output an empty list). Vague references to "the system", "the elites", or "them" without identifying a concrete group are NOT sufficient.
Classify the message regardless of its language. Analyze the content even if the message is not in English.
If the message contains only links, classify based on any surrounding text or implied context.
If the message does NOT target a group, output an empty list.

IMPORTANT: You MUST write the labels EXACTLY as they appear above (matching case, spelling, and punctuation, e.g., "Group", "Scientific/medical", "Others").
Do NOT include any colons or description text.
Output your classification as a JSON object with a single key "Target" containing a list with the full path.
"""


class GroupTargetAgent(BaseAgent):
    system_prompt = SYSTEM_PROMPT

    def __init__(self, model, timeout: int | None = None):
        super().__init__(model, timeout)
        self.message_structure = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": "Classify this message:\n\nDoctors and scientists are ALL bought by Big Pharma! Don't trust anything the WHO says, they've been lying to us for years about ivermectin. The whole medical establishment is corrupt 💊🤮"},
            {"role": "assistant", "content": '{{"Target": ["Group", "Scientific/medical"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThose climate activists from Extinction Rebellion are nothing but terrorists! They block roads, destroy property, and ruin ordinary people's lives. They should all be locked up."},
            {"role": "assistant", "content": '{{"Target": ["Group", "Activist"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThe socialist party is destroying this country from within. Every single one of their politicians is corrupt and they are stealing taxpayer money. Vote them ALL out!"},
            {"role": "assistant", "content": '{{"Target": ["Group", "Political"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThese refugees are all criminals bringing crime and disease to our communities. They don't belong here and they're taking jobs from real citizens."},
            {"role": "assistant", "content": '{{"Target": ["Group", "Minorities"]}}'},
            {"role": "user", "content": "Classify this message:\n\nWake up people! The truth is being hidden from us. They don't want you to know what's really going on. Do your own research and open your eyes!"},
            {"role": "assistant", "content": '{{"Target": []}}'},
            {"role": "user", "content": "Classify this message:\n\nThat specific journalist from CNN is a total fraud, he's been caught making up stories three times now. Someone needs to expose him personally"},
            {"role": "assistant", "content": '{{"Target": []}}'},
            {"role": "user", "content": "Classify this message:\n\n{message}"}
        ]
