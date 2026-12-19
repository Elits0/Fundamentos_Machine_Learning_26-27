# Inspección de poros — Elian Suarez

Examen del tercer parcial de Fundamentos de Machine Learning.

## Cómo reproducir
1. Descomprimir el ZIP en una carpeta y abrir esa carpeta en VS Code.
2. Abrir una terminal y ejecutar:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m jupyter notebook
   ```
3. Abrir `Examen_2D.ipynb`, seleccionar el entorno virtual, reiniciar el kernel y ejecutar todas las celdas de principio a fin. No se necesita una ruta absoluta. Los CSV, PNG y gráficos se vuelven a generar en resultados/ y figuras/.
   - La referencia `referencia_A.png` se conserva fija y debe revisarse visualmente antes de entregar.
   - Las celdas se ejecutaron secuencialmente en Python durante la preparación del ZIP y se guardaron sus salidas; el sandbox no permite iniciar un kernel Jupyter mediante sockets. La comprobación de reinicio y ejecución desde Jupyter debe realizarse en el equipo del estudiante.
4. Resultados: Otsu IoU 0,934488; adaptativo 0,923697. A (48 poros, 9 alargados, 9,37375% de cobertura); B (48, 37 alargados, 8,83025%). Inspeccionar B; con criterio solo de cobertura, elegir A.

## Publicación en GitHub (pendiente)
Crea un repositorio público vacío llamado Examen3Parcial en tu cuenta GitHub. Desde la carpeta descomprimida (sin incluir .venv):
```bash
git init
git add .
git commit -m "Examen tercer parcial - inspeccion de poros"
git branch -M main
git remote add origin https://github.com/Elits0/Examen3Parcial.git
git push -u origin main
```
Sustituye la URL si eliges otro nombre de repositorio. Comprueba la existencia del repositorio y copia la URL real a la primera celda Markdown del notebook. Guarda, vuelve a ejecutar, exporta nuevamente a PDF y actualiza el ZIP. No se afirma que este repositorio exista hasta que se publique.

## Archivos
- Notebook con código y salidas y exportación PDF.
- Informe institucional en DOCX y PDF de cinco páginas.
- CSV por objeto de ambos métodos, registro de componentes, IoU, medianas y RIC, seis pruebas; PNG de máscaras y evidencias.
- A.png, B.png y referencia_A.png.
- analisis.py y anotacion_manual.py: funciones y reproducción de la anotación (no se usan coordenadas manuales para segmentar automáticamente).

La referencia fue preparada visualmente con asistencia de IA antes de evaluar los algoritmos; no es una anotación independiente de otro evaluador humano. Revisa las evidencias y aprende a justificar los métodos.
