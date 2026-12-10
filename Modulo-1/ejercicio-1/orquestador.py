import asyncio
import time
from collections.abc import Awaitable, Callable


INICIO = time.perf_counter()


def registrar(mensaje: str) -> None:
    transcurrido = time.perf_counter() - INICIO
    print(f"[{transcurrido:5.2f} s] {mensaje}", flush=True)


async def gpt_4_call(demora: float = 0.4) -> str:
    registrar("GPT-4: inicia")
    await asyncio.sleep(demora)
    registrar("GPT-4: termina")
    return "Respuesta simulada de GPT-4"


async def claude_3_call(demora: float = 0.7) -> str:
    registrar("Claude 3: inicia")
    await asyncio.sleep(demora)
    registrar("Claude 3: termina")
    return "Respuesta simulada de Claude 3"


async def local_llama_call(demora: float = 2.5) -> str:
    registrar("Llama local: inicia")
    await asyncio.sleep(demora)
    registrar("Llama local: termina")
    return "Respuesta simulada de Llama local"


async def comparar_modelos() -> None:
    registrar("Iniciando tres modelos concurrentemente")
    try:
        async with asyncio.timeout(2):
            resultados = await asyncio.gather(
                gpt_4_call(),
                claude_3_call(),
                local_llama_call(),
            )
    except TimeoutError:
        registrar("Tiempo agotado: la consulta total superó los 2 segundos")
        registrar("El programa continúa con el siguiente lote")
    else:
        for resultado in resultados:
            registrar(resultado)


async def ejecutar_lote() -> None:
    semaforo = asyncio.Semaphore(2)
    activas = 0
    maximo_activas = 0

    llamadas: list[Callable[[float], Awaitable[str]]] = [
        gpt_4_call,
        claude_3_call,
        local_llama_call,
    ]

    async def llamada_limitada(numero: int) -> str:
        nonlocal activas, maximo_activas
        registrar(f"Llamada {numero}: en cola")
        async with semaforo:
            activas += 1
            maximo_activas = max(maximo_activas, activas)
            registrar(f"Llamada {numero}: entra (activas: {activas})")
            try:
                modelo = llamadas[(numero - 1) % len(llamadas)]
                return await modelo(0.25)
            finally:
                activas -= 1
                registrar(f"Llamada {numero}: sale (activas: {activas})")

    registrar("Iniciando lote de diez llamadas; máximo dos activas")
    try:
        async with asyncio.timeout(2):
            resultados = await asyncio.gather(
                *(llamada_limitada(numero) for numero in range(1, 11))
            )
    except TimeoutError:
        registrar("Tiempo agotado: el lote superó los 2 segundos")
    else:
        registrar(f"Lote terminado: {len(resultados)} respuestas")
    registrar(f"Máximo de llamadas simultáneas observado: {maximo_activas}")


async def main() -> None:
    await comparar_modelos()
    await ejecutar_lote()


if __name__ == "__main__":
    asyncio.run(main())
