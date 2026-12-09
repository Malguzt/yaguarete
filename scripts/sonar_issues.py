import argparse
from collections import Counter
import os
import sys

import requests

PROJECT_KEY = "yaguarete"
SONAR_REQUEST_TIMEOUT = (3.05, 15)


def search_issues(params):
    url = os.getenv("SONAR_URL", "http://localhost:9000").replace("sonarqube-local", "localhost")
    with requests.Session() as session:
        session.auth = (os.environ["SONAR_TOKEN"], "")
        response = session.get(f"{url.rstrip('/')}/api/issues/search", params=params, timeout=SONAR_REQUEST_TIMEOUT)
        response.raise_for_status()
        return response.json().get("issues", [])


def list_issues():
    params = {
        "componentKeys": PROJECT_KEY,
        "ps": 100, # Page size
        "resolved": "false"
    }

    issues = search_issues(params)
    if not issues:
        print(f"No se encontraron issues abiertos para el proyecto '{PROJECT_KEY}'.")
        return

    # Count occurrences by message/rule
    counts = Counter([f"{i.get('message')} [{i.get('rule')}]" for i in issues])

    print(f"\n--- Resumen de Issues en {PROJECT_KEY} ---")
    print(f"{'Ocurrencias':<12} | {'Issue [Regla]'}")
    print("-" * 50)
    for issue, count in counts.most_common():
        print(f"{count:<12} | {issue}")

    print(f"\nTotal: {len(issues)} issues únicos.")
    print("-" * 50)
    print("Usa 'make sonar-issue-detail KEY=<key>' para ver más detalles.")
    print("Puedes obtener las claves (keys) listando todos los issues con el script directamente.")

def list_all_keys():
    params = {"componentKeys": PROJECT_KEY, "resolved": "false"}

    issues = search_issues(params)
    print(f"\n--- Lista de Claves de Issues (Keys) ---")
    for i in issues:
        print(f"{i.get('key')} -> {i.get('message')}")

def get_issue_detail(issue_key):
    params = {"issues": issue_key}

    issues = search_issues(params)
    if not issues:
        print(f"No se encontró el issue con clave: {issue_key}")
        return

    issue = issues[0]
    print(f"\n--- Detalle del Issue: {issue_key} ---")
    print(f"Mensaje:    {issue.get('message')}")
    print(f"Regla:      {issue.get('rule')}")
    print(f"Severidad:  {issue.get('severity')}")
    print(f"Componente: {issue.get('component')}")
    print(f"Línea:      {issue.get('line')}")
    print(f"Estado:     {issue.get('status')}")
    print(f"Autor:      {issue.get('author', 'N/A')}")
    print(f"Creación:   {issue.get('creationDate')}")
    print("-" * 50)

def list_top_issues(top_n):
    """Muestra los TOP N issues por ocurrencias y sus claves"""
    params = {
        "componentKeys": PROJECT_KEY,
        "ps": 100,  # Page size
        "resolved": "false"
    }

    issues = search_issues(params)
    if not issues:
        print(f"No se encontraron issues abiertos para el proyecto '{PROJECT_KEY}'.")
        return

    # Agrupar por message y contar
    issue_groups = {}
    for issue in issues:
        message = f"{issue.get('message')} [{issue.get('rule')}]"
        if message not in issue_groups:
            issue_groups[message] = []
        issue_groups[message].append(issue)

    # Ordenar por cantidad de ocurrencias
    sorted_issues = sorted(issue_groups.items(), key=lambda x: len(x[1]), reverse=True)

    print(f"\n--- Top {top_n} Issues con Mayor Ocurrencias ---")
    for idx, (message, issues_list) in enumerate(sorted_issues[:top_n], 1):
        print(f"\n{idx}. {message} ({len(issues_list)} ocurrencias)")
        print("   Keys:")
        for issue in issues_list:
            print(f"   - {issue.get('key')}")

def main(argv=None):
    parser = argparse.ArgumentParser(description="Herramienta CLI para SonarQube Issues")
    parser.add_argument("--list", action="store_true", help="Lista resumen de issues")
    parser.add_argument("--keys", action="store_true", help="Lista todas las claves de issues")
    parser.add_argument("--top", type=int, default=0, help="Muestra solo los TOP N issues por ocurrencias y sus keys")
    parser.add_argument("--detail", type=str, help="Muestra el detalle de un issue por su clave (key)")

    args = parser.parse_args(argv)

    if not any((args.list, args.top, args.keys, args.detail)):
        parser.print_help()
        return 0
    if not os.getenv("SONAR_TOKEN"):
        print("Error: SONAR_TOKEN no está configurado. Verifica tu archivo .env", file=sys.stderr)
        return 1
    try:
        if args.list:
            list_issues()
        elif args.top:
            list_top_issues(args.top)
        elif args.keys:
            list_all_keys()
        elif args.detail:
            get_issue_detail(args.detail)
    except (requests.exceptions.RequestException, ValueError) as error:
        print(f"Error al consultar SonarQube: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    sys.exit(main())
