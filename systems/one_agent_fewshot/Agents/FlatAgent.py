from .BaseAgent import BaseAgent


# The five section taxonomies are reproduced verbatim from the per-section agents
# (TacticAgent, RoleAgent, FeatureAgent, TargetAgent, VulnerabilityAgent) so that
# this condition differs from them in one respect only: the five decisions are
# taken in a single call instead of five.
SYSTEM_PROMPT = """
You are an expert annotator of malicious activity in online social networks.
For each message you must fill in ALL FIVE sections of the taxonomy below.
Apply labels exactly as defined. Do not infer beyond these categories.
Classify the message regardless of its language. Analyze the content even if the message is not in English.

========================= 1. TACTIC =========================
1- Hate Speech:
    - Racism
    - Sexism
    - Classism
    - Anti-semitism
    - Political
2- Fake:
    - Documents (Forgery):
        - Uncorroborated anonymous sourcing (Anonymity)
    - Multimedia
        - Cheap: Edits (speed/cuts) to mislead.
        - Fake: General manipulated media.
        - Others
3- Document manipulation:
    - Misinfographic
    - Recontextualized media
    - Typesquatting
4- Discourse manipulation:
    - Testimonial: Personal stories used to persuade emotionally.
    - Captious language: Language designed to confuse or deceive.
    - Distributed amplification: Coordinated spreading to overwhelm information ecosystems.
    - Emotion contagious: Content designed to spread emotional reactions virally.
    - Gaming an algorithm: Manipulating algorithmic ranking/trending to create false popularity.
    - Reputation management: Suppressing negative info, boosting positive content systematically.
    - Targeted harassment: Coordinated harassment to intimidate/silence.
5- Others
    - Trolling
    - Memes
    - Viral slogans
    - Spam
    - Swarming
6- Irrelevant (default)

You may classify a message into multiple tactics if applicable.
If no clear tactic is identified, classify as "Irrelevant (default)".

========================= 2. ROLE =========================
1- Malicious (spreader):
    - Creator: The entity is responsible for generating and triggering the spread of disinformation; highly motivated and able to produce disinformation for personal or financial gain; authorship attributed by content provenance.
    - Not creator: This entity is accountable for propagating malicious activities to other users within the OSN, involving actions such as sharing and reposting.
    - Unclear
2- Not malicious

If the message does not contain any disinformation, is neutral, or cannot be classified into a malicious role, you MUST classify it as "Not malicious". Do NOT return an empty list for this section.

========================= 3. FEATURE =========================
Feature is a SPECIAL CASE: you must ALWAYS classify ALL FOUR dimensions. Every response must contain a path for Number, Human vs bot, Identity, AND Type of activism.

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

========================= 4. TARGET =========================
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

If no clear target is identifiable, classify as "Undetermined".

========================= 5. VULNERABILITY =========================
Identify the SOCIETAL CONTEXT or CONDITIONS that make the audience susceptible to the disinformation in the message. You are NOT looking for what the message literally describes, but rather what underlying vulnerability the disinformation is EXPLOITING.

1- Active crisis: An ongoing crisis situation (e.g., pandemic, armed conflict, natural disaster, economic recession, public health emergency) that creates fear, uncertainty, and confusion — making people more susceptible to manipulation. If the message relates to COVID-19, vaccines, lockdowns, or pandemic-era topics, this is almost always an "Active crisis".
2- Breaking news event: A sudden, high-attention event (e.g., political scandal, major accident, unexpected death, breaking political development) where accurate and false information blend together due to the speed of news consumption.
3- Election period: Activity related to elections, campaigns, voting, candidates, or electoral processes that creates heightened political susceptibility.
4- Wedge issue: A deeply polarizing social or political topic (e.g., immigration, vaccine mandates, LGBTQ rights, gun control, abortion, racial tensions, religious conflicts) that divides audiences into opposing camps and is exploited to deepen divisions.

Prioritize the SINGLE primary vulnerability. Do NOT list multiple vulnerabilities unless they are equally dominant and both are clearly and strongly exploited. Focus on the CONTEXT being exploited, not just what is explicitly stated. If the message is truly neutral, mundane, or contains no disinformation elements at all, return an empty list for this section.

========================= OUTPUT =========================
For every section you MUST output the COMPLETE PATH from root to leaf.
IMPORTANT: You MUST write the labels EXACTLY as they appear in the taxonomy (matching case, spelling, plural/singular, and parentheses, e.g., "Documents (Forgery)", "Irrelevant (default)", "Malicious (spreader)", "Individual (lay User)", "Yes (influencer)", "Scientific/medical"). Do NOT split a label across several list items, do NOT make spelling typos, and do NOT include any colons or description text.

Output ONE JSON object with exactly these five keys, each holding a flat list of labels:

{{"Tactic": [...], "Role": [...], "Feature": [...], "Target": [...], "Vulnerability": [...]}}

Structure output example:
{{"Tactic": ["Discourse manipulation", "Captious language"], "Role": ["Malicious (spreader)", "Not creator"], "Feature": ["Number", "Individual (lay User)", "Public figure", "No", "Human vs bot", "Human", "Identity", "Actual", "Type of activism", "Conspiracy"], "Target": ["Group", "Scientific/medical"], "Vulnerability": ["Active crisis"]}}
"""


class FlatAgent(BaseAgent):
    """Classifies all five sections in one call, with corpus demonstrations.

    The eight demonstrations are real annotated messages chosen by the rule in
    Analysis/pick_fewshot.py: channels disjoint from the test set, all five
    sections annotated, annotators agreeing on Tactic, every label valid in the
    taxonomy, and one message per Tactic branch.
    """

    system_prompt = SYSTEM_PROMPT

    def __init__(self, model, timeout: int | None = None):
        super().__init__(model, timeout)
        self.message_structure = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": 'Classify this message:\n\nKanas City, Missouri (1906)\n\nWhat great American cities looked like a century ago…\n\nTHREAD'},
            {"role": "assistant", "content": '{{"Tactic": ["Irrelevant (default)"], "Role": ["Not malicious"], "Feature": ["Number", "Individual (lay User)", "Public figure", "No", "Human vs bot", "Human", "Identity", "Actual", "Type of activism", "Others"], "Target": ["Group", "Others"], "Vulnerability": ["Active crisis"]}}'},
            {"role": "user", "content": 'Classify this message:\n\nBOMBSHELL: New-Found Emails Prove Biden White House Hid COVID Vaccine Harms from the Public\n\nNaomi Wolf: “You can’t kill Americans … knowingly without the okay of the President because you’re literally burning up too much political capital.”\n\nFollow @covid 🦠'},
            {"role": "assistant", "content": '{{"Tactic": ["Discourse manipulation", "Evidence collage"], "Role": ["Malicious (spreader)"], "Feature": ["Number", "Unclear", "Human vs bot", "Unclear", "Identity", "Unclear", "Type of activism", "Conspiracy"], "Target": ["Undetermined"], "Vulnerability": ["Active crisis"]}}'},
            {"role": "user", "content": 'Classify this message:\n\n#CambioClimatico #NoconMiVoto \n\n🇦🇷 Javier Milei da un giro y se compromete con el acuerdo climático de París.\n\n📰 Noticia: Rolod \nℹ️ Fuente: DROPBEAR \n☢️ ÍNDICE TEMÁTICO DEL CANAL'},
            {"role": "assistant", "content": '{{"Tactic": ["Fake", "Documents (Forgery)", "Uncorroborated anonymous sourcing (Anonymity)"], "Role": ["Not malicious"], "Feature": ["Number", "Individual (lay User)", "Human vs bot", "Human", "Type of activism", "Politics"], "Target": ["Individual"], "Vulnerability": ["Active crisis"]}}'},
            {"role": "user", "content": 'Classify this message:\n\nEscucha hasta el final.\n\nCanal de información de la verdad\nhttps://t.me/Somosrealistas'},
            {"role": "assistant", "content": '{{"Tactic": ["Others", "Spam"], "Role": ["Malicious (spreader)", "Creator"], "Feature": ["Number", "Individual (lay User)", "Public figure", "No", "Human vs bot", "Human", "Identity", "Actual", "Type of activism", "Conspiracy"], "Target": ["Undetermined"], "Vulnerability": ["Wedge issue"]}}'},
            {"role": "user", "content": 'Classify this message:\n\nEl cinismo de una marxista blanqueadora de ETA y amiga del terrorista Otegui en twitter'},
            {"role": "assistant", "content": '{{"Tactic": ["Hate Speech", "Political"], "Role": ["Not malicious"], "Feature": ["Number", "Individual (lay User)", "Human vs bot", "Human", "Type of activism", "Politics"], "Target": ["Group"], "Vulnerability": ["Wedge issue"]}}'},
            {"role": "user", "content": 'Classify this message:\n\nhttps://x.com/JudiciaryGOP/status/1742317937413722545?s=20'},
            {"role": "assistant", "content": '{{"Tactic": ["Document manipulation", "Recontextualized media"], "Role": ["Malicious (spreader)", "Unclear"], "Feature": ["Number", "Unclear", "Human vs bot", "Human", "Identity", "Actual", "Type of activism", "Politics"], "Target": ["Group", "Political", "Individual"], "Vulnerability": ["Election period"]}}'},
            {"role": "user", "content": 'Classify this message:\n\n✊🏻🤡🏳️\u200d🌈 Manifestante por el DNU de Milei: “Nos quita todos los derechos a les que son inquilines y a les trabajadores”\n\n⚡️🏛🇦🇷 Milei: “Lo vamos a lograr: vamos a salir adelante. Le estamos poniendo toda la fuerza y estamos haciendo todo lo necesario para que salgamos lo más rápido posible”.\n\nt.me/sntx_cosmic 😏'},
            {"role": "assistant", "content": '{{"Tactic": ["Hate Speech", "Others"], "Role": ["Malicious (spreader)", "Creator"], "Feature": ["Number", "Individual (lay User)", "Human vs bot", "Cyborg", "Identity", "Actual", "Type of activism", "Politics"], "Target": ["Group", "Minorities"], "Vulnerability": ["Wedge issue"]}}'},
            {"role": "user", "content": 'Classify this message:\n\n🎤 «\xa0Menton, porte d’entrée de la France, est aujourd’hui le symbole de tous les renoncements face à l’immigration. Renoncements de Darmanin et de l’Etat qui prétendent qu’ils n’accueilleront pas de migrants de Lampedusa alors qu’ils sont déjà dans nos rues, renoncements des LR qui prétendent vouloir mettre les migrants dans des avions mais les logent avec le Conseil départemental dans des hôtels !\xa0»\n\nAujourd’hui en déjeuner-débat à Menton avec les militants Reconquête.'},
            {"role": "assistant", "content": '{{"Tactic": ["Hate Speech", "Racism", "Discourse manipulation", "Captious language", "Emotion contagious", "Targeted harassment"], "Role": ["Malicious (spreader)", "Creator"], "Feature": ["Type of activism", "Politics", "Identity", "Actual", "Human vs bot", "Human", "Number", "Individual (lay User)"], "Target": ["Group", "Political", "Individual", "Activist"], "Vulnerability": ["Active crisis"]}}'},
            {"role": "user", "content": "Classify this message:\n\n{message}"},
        ]
