# Disser Labeler

Интерактивное приложение для разметки событий во временных рядах с упором на разметку импульсов тока.

## Установка

```bash
pip install -r requirements.txt
```

Требования: Python 3.10+, numpy, scipy, matplotlib, PyQt5, PyYAML.

## Использование

В `config.yaml` укажите путь к папке с `.npz` файлами и имя файла меток:

```yaml
data_folder: "../cgl"
selections_file: "selections.json"
```

Запуск:

```bash
python labeler.py
```

ЛКМ — начало и конец выделения, ПКМ по границе — удаление, пробел / «Next Plot» — следующий участок. Метки сохраняются в `selections.json`.

## Лицензия

MIT

## Контакты

Email: danilnizamov98@gmail.com
Telegram: @nizamovdanil
