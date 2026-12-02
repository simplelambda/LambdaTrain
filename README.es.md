# LambdaTrain

*Read in English: [README.md](README.md)*

**LambdaTrain** es una librería Python independiente de propósito general para entrenamiento científico, evaluación y composición de procedimientos de aprendizaje dentro del ecosistema SimpleLambda.

## Posición en el ecosistema SimpleLambda

```text
Investigador → LambdaForge → LambdaTrain → Modelos nativos y componentes científicos (p. ej. LambdaModels)
```

- **Independiente**: puede utilizarse directamente desde Python sin requerir `LambdaForge` ni `LambdaModels`.
- **Interoperabilidad nativa**: entrena directamente módulos `torch.nn.Module` (PyTorch nativo, Torchvision, `LambdaModels`, modelos propios) y estimadores clásicos compatibles con scikit-learn sin exigir herencia de una superclase propietaria.
- **Agnóstico a los datos**: soporta datos estructurados, jerárquicos, grafos, bolsas MIL y múltiples dominios de observación de longitud variable en un mismo lote (`StructuredBatch`, `collate_domains`, `DynamicBatchSampler`).
- **Rigor científico**: pérdidas con enmascaramiento seguro frente a `NaN`, métricas reutilizables con agregación agrupada y planificación independiente (`MetricScheduler`), *early stopping* sobre observaciones frescas, planes de partición inmutables (`SplitPlan`) con cierre transitivo y MILP, validación cruzada y validación cruzada anidada libres de fuga de datos, recuperación exacta por época y procedimientos componibles (preentrenamiento, transferencia, JTT y JTT iterativo).

## Instalación

```bash
pip install -e .                  # Núcleo ligero (sin PyTorch ni scikit-learn)
pip install -e ".[neural]"        # Backend nativo de PyTorch
pip install -e ".[lightning]"     # Backend de PyTorch Lightning
pip install -e ".[classical]"     # Backend clásico (scikit-learn, sin PyTorch)
pip install -e ".[evaluation]"    # Particionado MILP estratificado por grupos
pip install -e ".[dev]"           # Herramientas de desarrollo y pruebas
```

## Documentación

- [Arquitectura y ADRs](docs/ARCHITECTURE_AND_ADRS.md)
- [API Pública y Compatibilidad](docs/PUBLIC_API_AND_COMPATIBILITY.md)
- [Matriz de Migración desde LambdaForge](docs/migration/MIGRATION_MATRIX.md)
- [Guía de Contribución y Skills](AGENTS.md)
