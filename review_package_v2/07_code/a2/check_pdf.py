import fitz

doc = fitz.open('report/main_a2.pdf')
print('PDF Page count:', len(doc))
for i in range(len(doc)):
    page = doc[i]
    text = page.get_text()
    first_line = text.splitlines()[0] if text.splitlines() else ''
    print(f'Page {i+1} has {len(text)} chars: {first_line[:60]}')
