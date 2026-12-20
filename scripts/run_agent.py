"""CLI entrypoint to query the policy intelligence agent in the terminal."""

import argparse
import logging

from policy_intel.agent.loop import run_agent, run_agent_stream


def _print_result(result: dict, *, show_trace: bool) -> None:
    if show_trace:
        print(f"\n[steps={result['steps']}, tool_calls={len(result['tool_calls'])}]")
        for call in result["tool_calls"]:
            print(f"  - step {call['step']}: {call['name']}({call['arguments']})")
        print()
    print(result["answer"])


def _run_stream(question: str, *, show_trace: bool) -> None:
    printed_any = False
    need_newline = False
    for event in run_agent_stream(question):
        event_type = event["type"]
        if event_type == "token":
            print(event["text"], end="", flush=True)
            printed_any = True
            need_newline = True
        elif event_type == "tool_call" and show_trace:
            if need_newline:
                print()
                need_newline = False
            print(
                f"  - step {event['step']}: {event['name']}({event['arguments']})",
                flush=True,
            )
        elif event_type == "done":
            if need_newline:
                print()
            if not printed_any and event["answer"]:
                print(event["answer"])
            if show_trace:
                print(f"[steps={event['steps']}, tool_calls={len(event['tool_calls'])}]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions using the Policy Intelligence Agent.")
    parser.add_argument(
        "question",
        nargs="?",
        help="Question to ask. Omit to start an interactive terminal prompt.",
    )
    parser.add_argument(
        "--show-trace",
        action="store_true",
        help="Print steps and tool calls executed for each answer.",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable streaming and print the full answer once complete.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.question:
        if args.no_stream:
            result = run_agent(args.question)
            _print_result(result, show_trace=args.show_trace)
        else:
            _run_stream(args.question, show_trace=args.show_trace)
        return

    print("Policy Intelligence Agent (type 'exit' or Ctrl+D to quit)")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question or question.lower() in {"exit", "quit"}:
            if question.lower() in {"exit", "quit"}:
                break
            continue
        if args.no_stream:
            result = run_agent(question)
            _print_result(result, show_trace=args.show_trace)
        else:
            _run_stream(question, show_trace=args.show_trace)


if __name__ == "__main__":
    main()

