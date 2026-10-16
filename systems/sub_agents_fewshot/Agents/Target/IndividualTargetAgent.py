


from Agents.BaseAgent import BaseAgent


SYSTEM_PROMPT = """
You are an expert agent specialised in determining whether the TARGET of a disinformation message is an INDIVIDUAL person.
Your ONLY task is to decide if the message targets a specific individual, and if so, classify the sub-type.

INDIVIDUAL target taxonomy:
- Activist: a person advocating for a cause
- Political: a person involved in party activities or holding office
- Scientific/medical: a researcher, clinician, or healthcare professional
- Minorities: a person belonging to a social identity minority
- Others: any other individual target

Only classify a target if the message actively attacks, blames, delegitimizes, or harasses a SPECIFIC NAMED OR IDENTIFIABLE individual. If the message only mentions an individual as a victim of a tragedy (e.g., reporting the sudden death of a child or public figure) without attacking them, you MUST NOT classify them as a target (output an empty list). General attacks on "the elites", "the government", or unnamed groups of people are NOT individual targets.
Classify the message regardless of its language. Analyze the content even if the message is not in English.
If the message contains only links, classify based on any surrounding text or implied context.
If the message does NOT target an individual, output an empty list.

IMPORTANT: You MUST write the labels EXACTLY as they appear above (matching case, spelling, and punctuation, e.g., "Individual", "Scientific/medical", "Others").
Do NOT include any colons or description text.
Output your classification as a JSON object with a single key "Target" containing a list with the full path.
"""


class IndividualTargetAgent(BaseAgent):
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
            {"role": "user", "content": "Classify this message:\n\nThe vaccine is killing people! Big Pharma and the elites don't care about us, they only care about profits. The whole system is corrupt and rotten to the core!"},
            {"role": "assistant", "content": '{{"Target": []}}'},
            {"role": "user", "content": "Classify this message:\n\nAll mainstream media outlets are controlled by the globalist elites. Every single news channel pushes the same propaganda narrative"},
            {"role": "assistant", "content": '{{"Target": []}}'},
            {"role": "user", "content": "Classify this message:\n\n{message}"}
        ]
