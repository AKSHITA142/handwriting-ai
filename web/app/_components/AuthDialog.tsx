"use client";

import { useEffect, useRef } from "react";
import AuthForm from "./AuthForm";

/** The sign-up form as a pop-up. Esc, the ✕ and a click beside it close it. */
export default function AuthDialog({ onClose }: { onClose: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dialog = ref.current;
    dialog?.showModal();
    return () => dialog?.close();
  }, []);

  return (
    <dialog
      ref={ref}
      className="popup"
      aria-label="Create your account or sign in"
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onMouseDown={(e) => e.target === e.currentTarget && onClose()}
    >
      <AuthForm first="signup" />
      <button type="button" className="close" aria-label="Close" onClick={onClose}>
        ✕
      </button>
    </dialog>
  );
}
