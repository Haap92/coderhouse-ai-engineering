# Ejercicio 1: orquestador concurrente de modelos

Simula tres consultas a modelos con `asyncio.sleep()`. La primera demostración
inicia las tres llamadas juntas; la llamada a Llama tarda 2,5 segundos y activa
el timeout de 2 segundos. El programa captura `TimeoutError` y continúa.

La segunda demostración programa diez llamadas, pero `asyncio.Semaphore(2)`
permite que solo dos estén activas al mismo tiempo. Los logs muestran cuándo
cada llamada entra y sale, y el máximo observado al finalizar.

## Ejecutar

Desde esta carpeta, con Python 3.12 o superior:

```bash
python3 orquestador.py
```

No se necesitan paquetes externos ni claves de API.
