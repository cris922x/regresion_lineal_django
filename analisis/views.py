# analisis/views.py
import os
import uuid
import base64
from django.shortcuts import render, redirect
from django.conf import settings
from .forms import UploadCSVForm, SelectVarsForm

import pandas as pd
import matplotlib
matplotlib.use('Agg')  # backend sin interfaz gráfica
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

def save_uploaded_file(f):
    uploads_dir = os.path.join(settings.MEDIA_ROOT, 'uploads')
    os.makedirs(uploads_dir, exist_ok=True)
    filename = f'{uuid.uuid4().hex}_{f.name}'
    path = os.path.join(uploads_dir, filename)
    with open(path, 'wb+') as destination:
        for chunk in f.chunks():
            destination.write(chunk)
    return path

def plot_scatter_and_reg(x, y, plot_path):
    plt.figure(figsize=(6,4))
    plt.scatter(x, y)
    # ajustar linea
    model = LinearRegression()
    X_reshaped = x.values.reshape(-1,1)
    model.fit(X_reshaped, y.values)
    y_pred = model.predict(X_reshaped)
    # dibujar linea
    x_line = pd.Series(sorted(x.unique()))
    plt.plot(x_line, model.predict(x_line.values.reshape(-1,1)), linestyle='-', linewidth=2)
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.tight_layout()
    plt.savefig(plot_path, dpi=120)
    plt.close()
    return model, y_pred

def index(request):
    upload_form = UploadCSVForm()
    select_form = None
    context = {'upload_form': upload_form}

    if request.method == 'POST':
        # Subida de CSV
        if 'csv_file' in request.FILES:
            upload_form = UploadCSVForm(request.POST, request.FILES)
            if upload_form.is_valid():
                path = save_uploaded_file(request.FILES['csv_file'])
                # leer con pandas
                try:
                    df = pd.read_csv(path)
                except Exception as e:
                    context['error'] = f'Error al leer CSV: {e}'
                    return render(request, 'analisis/index.html', context)
                # preparar formulario para seleccionar variables
                choices = [(col, col) for col in df.columns]
                select_form = SelectVarsForm(initial={'csv_path': path})
                select_form.fields['x_column'].choices = choices
                select_form.fields['y_column'].choices = choices
                context.update({'select_form': select_form, 'columns': df.columns.tolist(), 'csv_path': path})
                return render(request, 'analisis/index.html', context)

        # Selección de variables y análisis
        elif 'x_column' in request.POST:
            # reconstituir el form con choices (csv_path nos ayuda a leer el CSV)
            csv_path = request.POST.get('csv_path')
            if not csv_path or not os.path.exists(csv_path):
                context['error'] = 'Archivo CSV no encontrado. Vuelve a subirlo.'
                return render(request, 'analisis/index.html', context)
            # crear form con choices a partir del CSV
            try:
                df = pd.read_csv(csv_path)
            except Exception as e:
                context['error'] = f'Error al leer CSV: {e}'
                return render(request, 'analisis/index.html', context)

            choices = [(col, col) for col in df.columns]
            select_form = SelectVarsForm(request.POST)
            select_form.fields['x_column'].choices = choices
            select_form.fields['y_column'].choices = choices

            if select_form.is_valid():
                x_col = select_form.cleaned_data['x_column']
                y_col = select_form.cleaned_data['y_column']

                # tomar solo series numéricas (int/float) cuando sea posible
                try:
                    x = pd.to_numeric(df[x_col], errors='coerce').dropna()
                    y = pd.to_numeric(df[y_col], errors='coerce').dropna()
                except Exception as e:
                    context['error'] = f'Error al procesar columnas: {e}'
                    return render(request, 'analisis/index.html', context)

                # alinearlos por índice común
                df_xy = pd.concat([x, y], axis=1).dropna()
                x = df_xy[x_col]
                y = df_xy[y_col]

                # Guardar gráfico
                plots_dir = os.path.join(settings.MEDIA_ROOT, 'plots')
                os.makedirs(plots_dir, exist_ok=True)
                plot_filename = f'{uuid.uuid4().hex}_scatter.png'
                plot_path = os.path.join(plots_dir, plot_filename)

                model, y_pred = plot_scatter_and_reg(x, y, plot_path)

                # métricas
                coef = float(model.coef_[0])
                intercept = float(model.intercept_)
                r2 = float(r2_score(y, y_pred))
                mse = float(mean_squared_error(y, y_pred))

                # interpretación simple
                direction = 'positiva' if coef > 0 else 'negativa' if coef < 0 else 'sin relación'
                strength = 'débil'
                if r2 >= 0.75:
                    strength = 'fuerte'
                elif r2 >= 0.4:
                    strength = 'moderada'

                interpretation = (
                    f"La relación entre {x_col} (predictora) y {y_col} (dependiente) es {direction} "
                    f"con coeficiente de regresión {coef:.4f}. El intercepto es {intercept:.4f}. "
                    f"El R² es {r2:.3f} (relación {strength}). El MSE es {mse:.4f}."
                )

                # tabla de resultados (simplificada)
                results_table = {
                    'coeficiente': coef,
                    'intercepto': intercept,
                    'R2': r2,
                    'MSE': mse,
                }

                # preparar ruta para mostrar en template (URL relativa)
                plot_url = os.path.join(settings.MEDIA_URL, 'plots', plot_filename)

                context.update({
                    'select_form': select_form,
                    'plot_url': plot_url,
                    'results_table': results_table,
                    'interpretation': interpretation,
                    'x_col': x_col,
                    'y_col': y_col,
                    'csv_path': csv_path,
                })
                return render(request, 'analisis/index.html', context)

    # GET inicial
    return render(request, 'analisis/index.html', context)
