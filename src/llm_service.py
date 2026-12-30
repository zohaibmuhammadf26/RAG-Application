import os

from dotenv import load_dotenv
from groq import Groq
from google import genai


load_dotenv()


class LLMService:

    def __init__(self):

        self.provider = os.getenv(
            "LLM_PROVIDER", "groq"
        ).lower()

        if self.provider == "groq":

            self.model = os.getenv(
                "GROQ_MODEL", "openai/gpt-oss-120b"
            )

            self.client = Groq(
                api_key=os.getenv("GROQ_API_KEY"),
                timeout=30,
                max_retries=0
            )

        elif self.provider == "gemini":

            self.model = os.getenv(
                "GEMINI_MODEL", "gemini-3.8-flash"
            )

            self.client = genai.Client(
                api_key=os.getenv("GEMINI_API_KEY")
            )

        else:
            raise ValueError(
                f"Unsupported provider: {self.provider}"
            )

    def generate(self, system_prompt, user_prompt):

        if self.provider == "groq":

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": user_prompt
                    }
                ]
            )

            return response.choices[0].message.content or ""

        elif self.provider == "gemini":

            response = self.client.interactions.create(
                model=self.model,
                system_instruction=system_prompt,
                input=user_prompt
            )

            return response.output_text or ""