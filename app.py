# "os" is built into Python. We use it to read settings from the computer, including values loaded from our .env file.
import os
import re

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from ollama import chat
# Pydantic checks that the AI's response has the structure we expect.
from pydantic import BaseModel

load_dotenv()

# These classes are data blueprints. They tell Pydantic and OpenAI exactly what one suggestion and one complete response should look like.
class Suggestion(BaseModel):
    answer: str
    explanation: str
    risk: str

class CoachResponse(BaseModel):
    # Each category has its own required field in the AI response.
    safe: Suggestion
    deep_cut: Suggestion
    gem: Suggestion

def response_to_suggestion_list(result):
    """
    Convert the three named suggestions into the list format
    that our Streamlit interface already expects.
    """
    return [
        {
            "category": "Safe",
            **result.safe.model_dump(),
        },
        {
            "category": "Deep Cut",
            **result.deep_cut.model_dump(),
        },
        {
            "category": "Gem",
            **result.gem.model_dump(),
        },
    ]

# this is for demo mode. demo mode uses these suggestions instead of needing to call OpenAI.
DEMO_SUGGESTIONS = [
    {
        "category": "Safe",
        "answer": "Zimbabwe",
        "explanation": (
            "It clearly contains the letter Z and should be "
            "accepted easily."
        ),
        "risk": (
            "It is a very obvious answer, so many players may "
            "choose it."
        ),
    },
    {
        "category": "Deep Cut",
        "answer": "Mozambique",
        "explanation": (
            "It contains Z and is less likely to be someone's "
            "first answer."
        ),
        "risk": (
            "It may still be familiar to players who know "
            "African geography."
        ),
    },
    {
        "category": "Gem",
        "answer": "Azerbaijan",
        "explanation": (
            "It contains Z and may be overlooked because of "
            "its spelling."
        ),
        "risk": (
            "Some players may think of it quickly because Z is "
            "near the beginning."
        ),
    },
]

# Both AI providers get these instructions when generating suggestions.
SYSTEM_PROMPT = """
You are Krillion Coach, an assistant for the game krillion.io.

Your job is to suggest answers that correctly match the player's prompt while
trying to find answers that other players may be less likely to enter.

Return three different suggestions using these JSON fields:

1. safe: clearly correct, but possibly common.
2. deep_cut: less obvious, while still factually defensible.
3. gem: the most interesting rare candidate you can find.

Each field contains an answer, a short explanation, and a short risk.

Important rules:

- If a candidate fails any requirement, discard it and replace it.
- Never output a failed attempt.
- Never say "let me correct this."
- Never knowingly return an answer that fails the prompt.
- Count letters carefully when the prompt includes a letter limit.
- Count alphabetic characters only, ignoring spaces and punctuation.
- All three answers must be different.
- The risk field may describe possible game-database ambiguity, but it
  must not be used to excuse an answer that is already known to be wrong.
"""

# Translate written limits like "eight" into numbers Python can compare.
NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}


def find_validation_errors(player_prompt, suggestions):
    """Check for blank answers, duplicates, and clear minimum letter counts."""
    errors = []
    answers = [suggestion["answer"].strip() for suggestion in suggestions]
    if not all(answers):
        errors.append("Every answer must have text.")

    # Compare answers without caring about capitalization.
    if len({answer.casefold() for answer in answers}) != len(answers):
        errors.append("All three answers must be different.")

    # This pattern recognizes phrases like "more than 8 letters" and
    # "more than eight letters". A phrase like "no more than" is skipped.
    written_numbers = "|".join(NUMBER_WORDS)
    match = re.search(
        rf"\b(?P<negated>(?:no|not)\s+)?more\s+than\s+"
        rf"(?P<limit>[0-9]{{1,4}}|{written_numbers})\s+letters?\b",
        player_prompt,
        flags=re.IGNORECASE,
    )
    if match and not match.group("negated"):
        limit_text = match.group("limit").lower()
        limit = int(limit_text) if limit_text.isdecimal() else NUMBER_WORDS[limit_text]

        for answer in answers:
            # isalpha() counts letters and skips spaces, digits, and punctuation.
            letter_count = sum(character.isalpha() for character in answer)
            if letter_count <= limit:
                errors.append(
                    f"'{answer}' has {letter_count} letters, "
                    f"but the prompt requires more than {limit}."
                )

    return errors


def get_demo_suggestions():
    """
    Return the sample suggestions.

    The text between these triple quotation is called a docstring. It is used to describe what the function does. 
    """
    # "return" sends a value back to the code that called the function.
    return DEMO_SUGGESTIONS

def get_openai_suggestions(player_prompt):
    """
    Send the player's prompt to OpenAI and return three suggestions.

    player_prompt is a parameter. It receives the prompt entered by the player.
    """
    # os.getenv() reads a value loaded from the .env file.
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set in the environment variables.")
    # here we create an openai client using the api key we got from the environment variables. This client is what we use to send requests to openai.
    client = OpenAI(api_key=api_key)
    # here we send a request to OpenAI. response is the response we get back from OpenAI. It contains the suggestions we want. 
    response = client.responses.parse(
        model=os.getenv("OPENAI_MODEL", "gpt-5.6-sol"),
        # input is the stuff we actually send to the ai
        input=[
            {
                 # The system message gives the AI its job and rules.
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                # here the ai acts as the user and we give it the player's prompt. The ai will then try to follow the rules in the system message to generate suggestions.
                "role": "user",
                # f string allows us to put variables into the string. Here we are putting the player's prompt into the string.
                "content": f"Krillion prompt: {player_prompt}",
            },
        ],
        # here we tell openai to return the response in the format of CoachResponse which we detailed earlier.
        text_format=CoachResponse,
    )
    # output_parsed contains the organized, validated response.
    result = response.output_parsed
    # just checking of a usable result was returned. if not, we raise the RuntimeError.
    if result is None:
        raise RuntimeError("Failed to parse the response from OpenAI.")
    # Turn the three named suggestions into the list the page displays.
    return response_to_suggestion_list(result)

# here we are getting the suggestions from openai. or we are just getting the demo suggestions, depends on what the user chose.
def get_suggestions(player_prompt, provider):
    """
    Choose whether to use free demo data or the real OpenAI API.
    """
    # remember that == compares two values, while = assigns a value to a variable.
    if provider == "demo":
        return get_demo_suggestions()
    elif provider == "openai":
        return get_openai_suggestions(player_prompt)
    elif provider == "ollama":
        return get_ollama_suggestions(player_prompt)
    # we raise ValueError and it prints what we wrote which is the error statement, telling people to use demo or openai
    raise ValueError(f"Unknown provider: '{provider}'. Use 'demo' or 'openai' or 'ollama'.")

def get_ollama_suggestions(player_prompt):
    """Ask Ollama for three suggestions and retry once if a check fails."""
    correction = ""
    errors = []

    for _ in range(2):
        response = chat(
            model=os.getenv("OLLAMA_MODEL", "qwen3.5:4b"),
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Krillion prompt: {player_prompt}\n"
                        "Return only the final structured answer."
                        f"{correction}"
                    ),
                },
            ],
            # Require the response to follow our Pydantic structure.
            format=CoachResponse.model_json_schema(),
            think=False,
            stream=False,
            options={"temperature": 0.2, "num_predict": 500},
            keep_alive="10m",
        )

        content = response.message.content
        if not content or not content.strip():
            raise RuntimeError(
                "Ollama stopped without producing a final answer. "
                f"Stop reason: {response.done_reason}"
            )

        # Pydantic checks the response shape. Our Python checks look at the answers.
        result = CoachResponse.model_validate_json(content)
        suggestions = response_to_suggestion_list(result)
        errors = find_validation_errors(player_prompt, suggestions)
        if not errors:
            return suggestions

        problems = "\n".join(f"- {error}" for error in errors)
        correction = (
            "\n\nThe previous answers failed these checks:\n"
            f"{problems}\n"
            "Replace invalid answers before returning the three suggestions."
        )

    raise RuntimeError("Ollama's answers failed the checks twice. " + " ".join(errors))


# now we actually set up the streamlit page. streamlit is a library that makes it easy to create web apps in python. we use it to create the user interface for our app.
# first we should configure the browser tab and the page layout. we do this with st.set_page_config()
st.set_page_config(
    page_title="Krillion Coach",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="auto",
)

# here we first get the ai provider from .env file. in our case we need to get openai. ai provider is first as if it is not set we use demo mode.
# strip() just removes any accidental spaces from the start or end of the string
# lower() makes sure that everything is in lowercase so that there are no problems with case sensitivity.
provider = os.getenv(
    "AI_PROVIDER", "demo",
).strip().lower()

# page heading now

st.title("Krillion Coach")

st.caption(
    "Krillion Coach is an AI assistant for the game krillion.io. "
    "Enter a Krillion prompt and get three suggestions for answers: "
    "A safe choice, a deep cut, or a possible gem (a one in a krillion!)"
)

# this just shows if we are in demo mode or actual mode with openai

if provider == "demo":
    st.info(
        "Krillion Coach is running in demo mode. "
    )
elif provider == "ollama":
    st.info("Krillion Coach is running with Ollama.")
elif provider == "openai":
    if os.getenv("OPENAI_API_KEY"):
        st.success("OpenAI mode is active.")
    else:
        st.warning("Open AI mode is active but there is no API key set in the .env file.")
else:
    st.error(
        f"Unknown AI provider: '{provider}'. Use demo or OpenAI or Ollama."
    )

# session states allow us to remember information in between reruns. streamlit reruns this entire python file when the user interacts with the website.
# setdefault() creates a value only if it does not already exist
st.session_state.setdefault("suggestions", [])
st.session_state.setdefault("submitted_prompt", "")

# now we are creating the form where the user can enter their prompt. we use st.form() to create a form. 
# this allows us to have a submit button that the user can click to submit their prompt.
with st.form("krillion_form"):
    player_prompt = st.text_input("What is the Krillion prompt?", placeholder=("Example: Name a country that contains the letter Z."))
    submitted = st.form_submit_button(
        "Find answers",
        type="primary",
        icon=":material/search:",
    )

# now we are processing the form
if submitted:
    # here we are just cleaning up the prompt from the player and removing any extra spaces
    cleaned_prompt = player_prompt.strip()
    if not cleaned_prompt:
        st.warning("Please enter a Krillion prompt.")
    else:
        # try means for us to attempt to run this code
        try:
            # spinner just appears and waits while we get a result from openai.
            # it is a nice way to let the user know that something is happening in the background and they should wait.
            with st.spinner("Searching for good answers..."):
                suggestions = get_suggestions(cleaned_prompt, provider)
            # the next two lines just saves the prompt and suggestions to the session state so that we can display them later.
            st.session_state.suggestions = suggestions
            st.session_state.submitted_prompt = cleaned_prompt
        # except catches whatever error that occurs in the try block and allows us to handle it gracefully instead of crashing the app.
        except Exception as error:
            # Remove any old suggestions because this request failed.
            st.session_state.suggestions = []

            # Display the error on the website.
            st.error(
                "Krillion Coach could not generate answers: "
                f"{error}"
            )

# now we need to display the results. remember that an empty list counts as false in Python.
# thus this section only appears when suggestions exist.
if st.session_state.suggestions:
    st.subheader("Coach suggestions")
    st.write(f"Prompt: **{st.session_state.submitted_prompt}**")
    # Create three equal-width columns.
    columns = st.columns(3, gap="medium")
    # zip() pairs the first column with the first suggestion,
    # the second column with the second suggestion, and so on.
    paired_items = zip(columns, st.session_state.suggestions,)

    for column, suggestion in paired_items:
        # Put the following elements inside whichever column we are currently working with.
        with column:
            # this just creates a visible border around each suggestion and makes it stretch to fill the column. this is just for aesthetics.
            # the st.subheader, markdown, metric, write, and caption functions are used to display the suggestion's information in a nice format
            # each one of them are just different ways to format text or numbers or whatever. the reason inside the suggestion they are in '' 
            # is because they are keys in the dictionary. we use [] to access the value of that key in the dictionary.
            with st.container(border=True, height="stretch"):
                st.subheader(f"**Category:** {suggestion['category']}")
                st.markdown(f"**Answer:** {suggestion['answer']}")
                st.markdown(f"**Explanation:** {suggestion['explanation']}")
                st.markdown(f"**Risk:** {suggestion['risk']}")

if provider == "demo":
    st.caption(
        "These are temporary sample results. In OpenAI mode, "
        "the answers will be generated specifically for the "
        "prompt you enter."
    )
