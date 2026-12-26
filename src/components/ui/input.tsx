// shadcn/ui input with local color and focus tokens.
export default function Input({ className = "", type, ...props }: React.ComponentProps<"input">) {
  return (
    <input
      type={type}
      data-slot="input"
      className={`w-full min-w-0 rounded-md border shadow-xs transition-[color,box-shadow] disabled:cursor-not-allowed disabled:opacity-50 focus-visible:ring-2 focus-visible:ring-[var(--green)] aria-invalid:border-red-500 ${className}`}
      {...props}
    />
  );
}
