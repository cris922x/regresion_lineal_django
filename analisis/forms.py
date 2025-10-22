# analisis/forms.py
from django import forms

class UploadCSVForm(forms.Form):
    csv_file = forms.FileField(label='Seleccionar archivo CSV', required=True)

class SelectVarsForm(forms.Form):
    x_column = forms.ChoiceField(label='Variable X (Predictora)')
    y_column = forms.ChoiceField(label='Variable Y (Dependiente)')
    csv_path = forms.CharField(widget=forms.HiddenInput())
