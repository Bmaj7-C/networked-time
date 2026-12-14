'''Download the 2018 GSS; ATUS files and replication package manually curated.'''
import urllib.request

from lib import DATA

GSS = 'https://gss.norc.org/content/dam/gss/get-the-data/documents/stata/2018_stata.zip'


def main():
    if not (DATA / 'gss2018.zip').exists():
        urllib.request.urlretrieve(GSS, DATA / 'gss2018.zip')


if __name__ == '__main__':
    main()
