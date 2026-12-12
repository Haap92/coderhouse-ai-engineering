"""Ejercicio 1: pregunta -> prompt -> modelo -> respuesta de texto."""

import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI


async def main() -> None:
    load_dotenv(Path(__file__).with_name(".env"))
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "tu_clave_de_openai":
        raise SystemExit(
            "Configurá una clave real en OPENAI_API_KEY dentro de .env; "
            "'tu_clave_de_openai' es solo un ejemplo."
        )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Sos un asistente de programación. En esta conversación, LCEL "
                "significa LangChain Expression Language. Respondé en español "
                "de forma clara y precisa.",
            ),
            ("human", "{pregunta}"),
        ]
    )
    modelo = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = prompt | modelo | StrOutputParser()

    respuesta = await chain.ainvoke(
        {"pregunta": "¿Qué es LCEL y para qué sirve?"}
    )
    print(respuesta)


if __name__ == "__main__":
    asyncio.run(main())
