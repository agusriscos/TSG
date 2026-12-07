# Reglas estrictas de edición del manuscrito (CS&F)

1. CONGELACIÓN NUMÉRICA: Prohibido inventar, recalcular o redondear de nuevo cualquier cifra, p-valor, intervalo de confianza o tamaño muestral. Solo se permite trasladar cifras ya existentes en el manuscrito o en el material suplementario verificando coincidencia exacta dígito a dígito.
2. CERO EXPERIMENTOS: Prohibido ejecutar scripts de simulación, entrenamiento de modelos o regeneración de datos. Solo se permiten comandos de lectura, búsqueda (grep), compilación LaTeX y git.
3. ALCANCE ACOTADO: En cada sesión, modifica ÚNICAMENTE las secciones y archivos indicados para la fase actual. No reescribas ni "mejores" secciones fuera de alcance.
4. INTEGRIDAD LATEX: No renombres ni elimines ningún `\label{...}` sin actualizar todas sus referencias (`\ref`, `\eqref`, `\autoref`) en el manuscrito principal y en el suplementario.
5. MODO PLAN PRIMERO: Antes de editar texto sustantivo (Fases 2, 3, 4A, 4B y 5), presenta un plan breve de cambios por sección y espera aprobación explícita.
6. VERIFICACIÓN OBLIGATORIA: Al terminar cada fase, compila el/los PDF(s), revisa los avisos del `.log` (referencias indefinidas, citas faltantes, errores y `Overfull \hbox`) y muestra el `git diff --stat` antes de cerrar la fase.
