import pandas as pd
path = "sample.pdf/student.xlsx"
df = pd.read_excel(path)
print(df)

print(dir(pd))
sheets = pd.read_excel(path, sheet_name = None)
print(sheets.keys())