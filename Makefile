MAIN = main

.PHONY: all manual clean distclean view

# Dùng latexmk với XeLaTeX (bắt buộc: preamble dùng fontspec + polyglossia)
all:
	latexmk -xelatex -interaction=nonstopmode $(MAIN).tex

# Biên dịch thủ công (4 lần để đảm bảo cross-reference)
manual:
	xelatex $(MAIN).tex
	bibtex  $(MAIN)
	xelatex $(MAIN).tex
	xelatex $(MAIN).tex

view:
	open $(MAIN).pdf

clean:
	latexmk -c
	rm -f *.bbl *.blg *.nav *.snm *.vrb

distclean: clean
	rm -f $(MAIN).pdf
