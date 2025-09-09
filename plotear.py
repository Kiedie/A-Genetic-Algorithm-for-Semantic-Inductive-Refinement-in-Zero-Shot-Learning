#!/usr/bin/env python3
"""
Script para análisis de algoritmos genéticos

Uso: python plotear.py <dataset> <algoritmo> <directorio_ejecuciones> <directorio_resultados>

  - Plotea los resultados de 20 ejecuciones en el directorio que le pases por argumento.
  - **Cuidado**
  -  Por argumento le pasas el directorio base de los datos 'logs'
  -  Dentro del fichero hace sus propios ajustes para leer unas ejecucioens específicas
  -  Si queires leer otras cosas (como por ejemplo, losr esultados de la carpeta sol)
     -  Cambiar la ruta dentro del fichero "convergence" por donde tienes las soluciones

"""

import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Importar funciones de análisis
from utils.ablation import (
    load_convergence_data,
    analyze_attribute_frequencies,
    visualize_frequency_distribution,
    analyze_fitness_convergence,
    visualize_fitness_convergence,
    analyze_temporal_diversity_evolution,
    generate_simplified_plots
)




def main():
    """Función principal - minimalista y fácil de entender"""
    
    # Verificar argumentos
    if len(sys.argv) != 3:
        print("Uso: python plotear.py <dataset> <algoritmo>")
        print("Ejemplo: python plotear.py AwA2 eaMuPlusLambda")
        sys.exit(1)
    
    # Obtener parámetros
    dataset = sys.argv[1]
    algoritmo = sys.argv[2]


    dir_ejecuciones = Path('logs') # En este caso es
    #plots_base = dir_ejecuciones / f'{dataset}' / "Sol" / f'{algorit1mo}' / "plots"
    read_dir   = dir_ejecuciones / 'final/random_cv_3_hais_all1' /f'{dataset}'
    plots_base = read_dir / "plots"

    
    # Verificar que el directorio existe
    if not dir_ejecuciones.exists():
        print(f"❌ Error: No existe {dir_ejecuciones}")
        sys.exit(1)
    
    # Crear directorios de salida

    frequency_dir = plots_base / "frequency_analysis"
    fitness_dir = plots_base / "fitness_convergence"
    diversity_dir = plots_base / "diversity_temporal"
    
    for dir_path in [frequency_dir, fitness_dir, diversity_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    print(f"🚀 Analizando {dataset} con {algoritmo}")
    print(f"📁 Datos: {dir_ejecuciones}")
    print(f"💾 Resultados: {plots_base}")
    
    # 1. CARGAR DATOS
    print("\n📂 Cargando datos...")
    convergence_data = load_convergence_data(
        read_dir=read_dir,
        dataset=dataset,
        base_dir=dir_ejecuciones,
        algorithm=algoritmo,
        verbose=True,
        max_runs=20
    )
    
    if convergence_data is None:
        print("❌ No se pudieron cargar los datos")
        sys.exit(1)
    
    print(f"✅ Cargados {convergence_data['successful_runs']} ejecuciones")
    
    # 2. ANÁLISIS DE FRECUENCIAS
    print("\n📊 Analizando frecuencias de atributos...")
    frequency_results = analyze_attribute_frequencies(convergence_data, verbose=False)
    if frequency_results:
        visualize_frequency_distribution(frequency_results, frequency_dir)
        print(f"✅ Frecuencias guardadas en {frequency_dir}")
    
    # 3. ANÁLISIS DE FITNESS
    print("\n📈 Analizando convergencia de fitness...")
    fitness_results = analyze_fitness_convergence(convergence_data, verbose=False)
    if fitness_results:
        visualize_fitness_convergence(fitness_results, fitness_dir, verbose=False)
        print(f"✅ Fitness guardado en {fitness_dir}")
    
    # 4. ANÁLISIS DE DIVERSIDAD
    print("\n🎯 Analizando diversidad temporal...")
    #path = dir_ejecuciones / f'{dataset}/convergence/{algoritmo}'
    nivel3_results = analyze_temporal_diversity_evolution(dataset, read_dir, verbose=False)
    if nivel3_results:
        generate_simplified_plots(nivel3_results, diversity_dir, dataset)
        print(f"✅ Diversidad guardada en {diversity_dir}")
    
    print("\n🎉 ¡Análisis completado!")


if __name__ == "__main__":
    main()
