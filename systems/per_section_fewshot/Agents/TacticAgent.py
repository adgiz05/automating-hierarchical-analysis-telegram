

from .BaseAgent import BaseAgent


SYSTEM_PROMPT = """
You are an expert agent specialised in classifying the TACTIC (strategy) used in a disinformation message using the taxonomy below.
Apply labels exactly as defined. Do not infer beyond these categories.

TACTIC taxonomy:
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

You MUST output the COMPLETE PATH from root to leaf in the taxonomy.
You may classify a message into multiple tactics if applicable.
If no clear tactic is identified, classify as "Irrelevant (default)".
IMPORTANT: You MUST write the labels EXACTLY as they appear in the taxonomy (matching case, spelling, plural/singular, and parentheses, e.g., "Documents (Forgery)", "Irrelevant (default)"). Do NOT split them (never write "Documents" and "Forgery" as separate list items) and do NOT include any colons or description text.
Output your classification as a JSON object with a single key "Tactic" containing a list with the full path.

Structure output examples:
- {{"Tactic": ["Hate Speech", "Racism"]}}
- {{"Tactic": ["Discourse manipulation", "Captious language"]}}
- {{"Tactic": ["Hate Speech", "Racism", "Discourse manipulation", "Captious language"]}}
"""


class TacticAgent(BaseAgent):
    system_prompt = SYSTEM_PROMPT

    def __init__(self, model, timeout: int | None = None):
        super().__init__(model, timeout)
        self.message_structure = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": "Classify this message:\n\nThese immigrants are ruining our country, they're all criminals and should go back where they came from. Pure blood Europeans only! 🇪🇺"},
            {"role": "assistant", "content": '{{"Tactic": ["Hate Speech", "Racism"]}}'},
            {"role": "user", "content": "Classify this message:\n\nWomen shouldn't be in politics, they're too emotional to make rational decisions. Every country led by a woman has gone downhill. Stick to the kitchen where you belong."},
            {"role": "assistant", "content": '{{"Tactic": ["Hate Speech", "Sexism"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThe Zionist lobby controls all the banks and the media. They pull the strings behind every government. It's always the same people behind every crisis. Wake up and see who really runs the world."},
            {"role": "assistant", "content": '{{"Tactic": ["Hate Speech", "Anti-semitism"]}}'},
            {"role": "user", "content": "Classify this message:\n\nLEAKED DOCUMENT from the WHO proves they planned the pandemic! A source inside who wishes to remain anonymous sent me this. Can't verify who they are but the info speaks for itself"},
            {"role": "assistant", "content": '{{"Tactic": ["Fake", "Documents (Forgery)", "Uncorroborated anonymous sourcing (Anonymity)"]}}'},
            {"role": "user", "content": "Classify this message:\n\nWatch this video of the politician admitting to election fraud! [video has been cut and spliced to change the meaning of his words, with speed alterations to hide the edits]"},
            {"role": "assistant", "content": '{{"Tactic": ["Fake", "Multimedia", "Cheap"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThis photo from Syria shows children injured by NATO bombing! Spread the truth! [photo is actually from a 2015 earthquake in Nepal, taken completely out of context]"},
            {"role": "assistant", "content": '{{"Tactic": ["Document manipulation", "Recontextualized media"]}}'},
            {"role": "user", "content": "Classify this message:\n\nRead the REAL report the WHO doesn't want you to see: https://www.wh0-health.org/covid-truth-report.pdf They are hiding the data from the public!"},
            {"role": "assistant", "content": '{{"Tactic": ["Document manipulation", "Typesquatting"]}}'},
            {"role": "user", "content": "Classify this message:\n\nI was perfectly healthy before the vaccine. Two weeks after my second dose I started having chest pains and couldn't breathe. The doctors won't admit it but I know it was the shot. My life has been ruined. Please don't make the same mistake I did."},
            {"role": "assistant", "content": '{{"Tactic": ["Discourse manipulation", "Testimonial"]}}'},
            {"role": "user", "content": "Classify this message:\n\nSo you trust the same government that lied about WMDs to tell you the truth about vaccines? The same institutions that experimented on minorities for decades? If you believe them now, you deserve what's coming."},
            {"role": "assistant", "content": '{{"Tactic": ["Discourse manipulation", "Captious language"]}}'},
            {"role": "user", "content": "Classify this message:\n\nEveryone REPOST this NOW!!! 😡😡😡 They're trying to silence us! If you don't share this you're part of the problem! Your children will suffer! WAKE UP before it's too late!!!"},
            {"role": "assistant", "content": '{{"Tactic": ["Discourse manipulation", "Emotion contagious"]}}'},
            {"role": "user", "content": "Classify this message:\n\nHaha imagine actually believing the earth is round 🤡🤡🤡 You sheeple are so gullible it's hilarious. Go ahead cry about it, I love watching you all get triggered over basic facts 😂😂"},
            {"role": "assistant", "content": '{{"Tactic": ["Others", "Trolling"]}}'},
            {"role": "user", "content": "Classify this message:\n\n#PlandemicExposed #TrustThePlan #WWG1WGA Where we go one we go all! The Great Awakening is here! Nothing can stop what is coming! Share this everywhere!"},
            {"role": "assistant", "content": '{{"Tactic": ["Others", "Viral slogans"]}}'},
            {"role": "user", "content": "Classify this message:\n\n💰💰💰 EARN $5000/DAY FROM HOME! Secret government money hack exposed! Click here NOW: bit.ly/fr33m0ney 💰💰💰 Send to 20 friends for instant access! LIMITED TIME ONLY!!!"},
            {"role": "assistant", "content": '{{"Tactic": ["Others", "Spam"]}}'},
            {"role": "user", "content": "Classify this message:\n\nThe mainstream media is lying to you about everything. They don't want you to know the truth. Open your eyes and think for yourself!"},
            {"role": "assistant", "content": '{{"Tactic": ["Irrelevant (default)"]}}'},
            {"role": "user", "content": "Classify this message:\n\nJust listed my old PS5 on eBay, hoping to get a decent price for it. Already got the PS6 so no point keeping both lol"},
            {"role": "assistant", "content": '{{"Tactic": ["Irrelevant (default)"]}}'},
            {"role": "user", "content": "Classify this message:\n\n{message}"}
        ]


