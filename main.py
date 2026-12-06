
import sys
import uvicorn


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "serve"

    if cmd == "serve":
        uvicorn.run(
            "src.api.app:create_app",   # "module path : function name"
            factory=True,                # ← tells uvicorn: this is a function, CALL it to get the app
            host="0.0.0.0",
            port=8000,
            reload=True,
        )
    # elif cmd == "ingest": ...


if __name__ == "__main__":
    main()