import 'package:flutter/material.dart';

import '../theme.dart';

/// Lets a registration step's header show a forward (→) arrow that does
/// exactly what the step's bottom "Next" button does (same checks).
///
/// The bottom button calls [StepNav.register] while building; the header's
/// [StepNextArrow] calls the action registered for the same page (route), so
/// it never triggers a different step's button.
class StepNav {
  StepNav._();

  static final Map<Route<dynamic>, VoidCallback?> _actions = {};

  /// Registers [action] as this page's "Next" action. Pass null while the
  /// page is busy (e.g. saving) to disable the arrow.
  /// Returns [action], so a button can use `onPressed: StepNav.register(context, …)`.
  static VoidCallback? register(BuildContext context, VoidCallback? action) {
    final route = ModalRoute.of(context);
    if (route == null) return action;
    _actions.removeWhere((r, _) => !r.isActive);
    _actions[route] = action;
    return action;
  }

  static VoidCallback? actionFor(BuildContext context) {
    final route = ModalRoute.of(context);
    return route == null ? null : _actions[route];
  }
}

/// Round forward arrow for registration step headers (matches the back button).
class StepNextArrow extends StatelessWidget {
  const StepNextArrow({super.key, this.size = 42});

  final double size;

  @override
  Widget build(BuildContext context) {
    return Tooltip(
      message: 'Next step',
      child: Material(
        color: Colors.white.withOpacity(0.14),
        shape: CircleBorder(side: BorderSide(color: AppTheme.tealMint.withOpacity(0.35))),
        child: InkWell(
          customBorder: const CircleBorder(),
          onTap: () {
            // Read the action at tap time: the bottom button registers it
            // during the same frame the header is built.
            final action = StepNav.actionFor(context);
            if (action != null) action();
          },
          child: SizedBox(
            width: size,
            height: size,
            child: const Icon(Icons.arrow_forward_rounded, color: Colors.white, size: 20),
          ),
        ),
      ),
    );
  }
}
